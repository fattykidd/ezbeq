import json
import os
import re
import time

import pytest
import requests
import yaml
from conftest import CapturingWsServer, HyperionSpyConfig
from werkzeug import Response

from ezbeq import main, peqfit
from ezbeq.catalogue import CatalogueEntry
from ezbeq.hyperion import (
    DEFAULT_PEAK_BANDS,
    SLOT_ID,
    BandConfig,
    Hyperion,
    HyperionError,
    StateWatcher,
    resolve_url,
)

ENTRY = CatalogueEntry('manual', {
    'title': 'Manual',
    'filters': [{'type': 'LowShelf', 'freq': 20.0, 'gain': 6.0, 'q': 0.7}],
})

SPEAKERS = [
    {'id': 4, 'speaker': 'Sub 1', 'type': 'SW', 'customName': ''},
    {'id': 15, 'speaker': 'Sub 2', 'type': 'SW', 'customName': 'Front Sub'},
    {'id': 16, 'speaker': 'Sub 3', 'type': 'SW', 'customName': ''},
]


@pytest.fixture(autouse=True)
def firmware(httpserver) -> dict:
    """
    Acts as the Hyperion's band listing, which tells ezbeq whether the firmware lets bands choose their filter type.
    Older firmware is the default; set typesSupported to True in a test to act as newer firmware.
    """
    current = {'typesSupported': False}

    def handler(_request):
        body = {'eq': []}
        if current['typesSupported']:
            body['typesSupported'] = True
        return Response(json.dumps(body), content_type='application/json')

    httpserver.expect_request(re.compile(r'^/api/atlas/speaker/\w+/eq$'), method='GET').respond_with_handler(handler)
    return current


def test_devices(hyperion_client):
    r = hyperion_client.get("/api/1/devices")

    assert r.status_code == 200
    assert r.json == {
        'type': 'hyperion',
        'name': 'master',
        'slots': [
            {
                'id': SLOT_ID,
                'last': 'Empty',
                'active': True,
                'author': None
            }
        ]
    }


def test_load_writes_every_band_to_every_speaker(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)

    r = load(hyperion_client)

    assert r.status_code == 200
    assert r.json['slots'][0]['last'] == 'Alien Resurrection'
    assert r.json['slots'][0]['author'] == 'aron7awol'
    bands = [1] + DEFAULT_PEAK_BANDS
    assert len(writes) == len(bands) * 2
    for speaker in ('4', '15'):
        assert sorted(w['eqId'] for w in writes if w['speakerId'] == speaker) == bands
    assert all(w['enabled'] is True for w in writes)
    assert 16 not in {w['eqId'] for w in writes}, 'the high shelf band must never be touched'


def test_default_bands_match_the_hyperion_layout():
    bands = BandConfig({})

    assert bands.shelf == 1, 'band 1 is the low shelf'
    assert bands.peaks == list(range(2, 16)), 'bands 2 to 15 are peaking filters; band 16 is the high shelf'


def test_loaded_bands_reproduce_the_entry(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)

    load(hyperion_client)

    # five stacked 33 Hz shelves are 25 dB, more than one band can hold, so this entry has to be fitted
    loaded = [as_filter(w) for w in writes if w['speakerId'] == '4']
    entry = [peqfit.Filter(peqfit.LOW_SHELF, 33.0, 5.0, 0.9)] * 5
    grid = peqfit.Grid(5.0, 300.0, peqfit.DEFAULT_FS)
    error = max(abs(a - b) for a, b in zip(grid.response(loaded), grid.response(entry), strict=True))
    assert error < 1.0


def test_cuts_are_written_before_boosts(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)

    load(hyperion_client)

    gains = [w['gain'] for w in writes]
    first_boost = next(i for i, g in enumerate(gains) if g > 0)
    assert all(g > 0 for g in gains[first_boost:])


def test_patch_loads_known_entry(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)

    r = hyperion_client.patch("/api/3/devices/master",
                              data=json.dumps({'slots': [{'id': SLOT_ID, 'entry': '123456_0'}]}),
                              content_type='application/json')

    assert r.status_code == 200
    assert r.json['slots'][0]['last'] == 'Alien Resurrection'
    assert writes


def test_patch_rejects_unknown_entry(hyperion_client):
    r = hyperion_client.patch("/api/3/devices/master",
                              data=json.dumps({'slots': [{'id': SLOT_ID, 'entry': 'missing'}]}),
                              content_type='application/json')

    assert r.status_code == 400
    assert r.json == {'message': 'Update failed : Unknown catalogue entry missing'}


def test_clear_flattens_every_configured_band(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)
    assert load(hyperion_client).status_code == 200
    writes.clear()

    r = hyperion_client.delete(f"/api/1/devices/master/filter/{SLOT_ID}")

    assert r.status_code == 200
    assert r.json['slots'][0]['last'] == 'Empty'
    assert len(writes) == (1 + len(DEFAULT_PEAK_BANDS)) * 2
    assert all(w['gain'] == 0.0 for w in writes)


def test_activate_slot(hyperion_client):
    r = hyperion_client.put(f"/api/1/devices/master/config/{SLOT_ID}/active")

    assert r.status_code == 200
    assert r.json['slots'][0]['active'] is True


def test_http_error_marks_the_slot_as_failed(hyperion_client, httpserver):
    httpserver.expect_request("/v1/speaker/eq", method="POST").respond_with_data('boom', status=500)

    r = load(hyperion_client)

    assert r.status_code == 500
    assert r.json['slots'][0]['last'] == 'ERROR'


def test_non_json_response_marks_the_slot_as_failed(hyperion_client, httpserver):
    httpserver.expect_request("/v1/speaker/eq", method="POST").respond_with_data('ok', content_type='text/plain')

    r = load(hyperion_client)

    assert r.status_code == 500
    assert r.json['slots'][0]['last'] == 'ERROR'


def test_wrong_band_in_response_marks_the_slot_as_failed(hyperion_client, httpserver):
    httpserver.expect_request("/v1/speaker/eq", method="POST").respond_with_json({'eqId': 99})

    r = load(hyperion_client)

    assert r.status_code == 500
    assert r.json['slots'][0]['last'] == 'ERROR'


def test_older_firmware_is_sent_no_filter_type(hyperion_client, httpserver):
    writes = expect_band_writes(httpserver)

    load(hyperion_client)

    assert writes
    assert all('type' not in w for w in writes)


# Alien Resurrection in the test catalogue stacks five identical low shelves (33 Hz, +5 dB, Q 0.9)
STACKED_SHELF = peqfit.Filter(peqfit.LOW_SHELF, 33.0, 5.0, 0.9)


def test_typed_firmware_gets_the_filters_as_authored(hyperion_client, httpserver, firmware):
    firmware['typesSupported'] = True
    writes = expect_band_writes(httpserver)

    r = load(hyperion_client)

    assert r.status_code == 200
    for speaker in ('4', '15'):
        bands = {w['eqId']: w for w in writes if w['speakerId'] == speaker}
        assert sorted(bands) == list(range(1, 16)), 'every configured band is written; band 16 is left alone'
        for band in range(1, 6):
            assert bands[band]['type'] == 'LS'
            assert (bands[band]['frequency'], bands[band]['gain'], bands[band]['q']) == (33.0, 5.0, 0.9)
        for band in range(6, 16):
            assert bands[band]['type'] == 'PK' and bands[band]['gain'] == 0.0


def test_typed_firmware_falls_back_to_a_fit_above_max_boost(httpserver, tmp_path, firmware):
    firmware['typesSupported'] = True
    writes = expect_band_writes(httpserver)
    client = make_client(httpserver, tmp_path, maxBoost=15)

    r = load(client)

    assert r.status_code == 200
    sub = [w for w in writes if w['speakerId'] == '4']
    assert [w['type'] for w in sub if w['eqId'] == 1] == ['LS']
    assert {w['type'] for w in sub if w['eqId'] != 1} == {'PK'}
    response = peqfit.Grid(5.0, 300.0, peqfit.DEFAULT_FS).response([typed_filter(w) for w in sub])
    assert max(response) <= 15.0 + 0.5, "the fit may overshoot maxBoost by its own error, never by more"


def test_always_fit_ignores_typed_firmware(httpserver, tmp_path, firmware):
    firmware['typesSupported'] = True
    writes = expect_band_writes(httpserver)
    client = make_client(httpserver, tmp_path, alwaysFit=True)

    load(client)

    assert [w['type'] for w in writes if w['speakerId'] == '4' and w['type'] == 'LS'] == ['LS']


def test_typed_clear_restores_the_default_layout(hyperion_client, httpserver, firmware):
    firmware['typesSupported'] = True
    writes = expect_band_writes(httpserver)
    load(hyperion_client)
    writes.clear()

    r = hyperion_client.delete(f"/api/1/devices/master/filter/{SLOT_ID}")

    assert r.status_code == 200
    sub = {w['eqId']: w for w in writes if w['speakerId'] == '4'}
    assert sorted(sub) == list(range(1, 16))
    assert sub[1]['type'] == 'LS'
    assert {sub[b]['type'] for b in range(2, 16)} == {'PK'}
    assert all(w['gain'] == 0.0 for w in writes)


def test_wrong_type_in_response_marks_the_slot_as_failed(hyperion_client, httpserver, firmware):
    firmware['typesSupported'] = True

    def handler(request):
        body = request.get_json()
        return Response(json.dumps({'eqId': body['eqId'], 'type': 'HS'}), content_type='application/json')

    httpserver.expect_request("/v1/speaker/eq", method="POST").respond_with_handler(handler)

    r = load(hyperion_client)

    assert r.status_code == 500
    assert r.json['slots'][0]['last'] == 'ERROR'


@pytest.mark.parametrize('filters,expected', [
    ([STACKED_SHELF] * 15, True),
    ([STACKED_SHELF] * 16, False),
    ([peqfit.Filter(peqfit.HIGH_SHELF, 60.0, -3.0, 0.7)], True),
    ([peqfit.Filter(peqfit.PEAKING, 0.5, 3.0, 1.0)], False),
    ([], False),
])
def test_which_entries_are_written_as_authored(filters, expected):
    layout = peqfit.Layout(has_low_shelf=True, peaking_bands=14)

    assert BandConfig({}).can_hold(filters, layout) is expected


def test_poor_fit_is_refused_without_touching_the_device(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    client = make_client(httpserver, tmp_path, maxFitError=0.001)

    r = load(client)

    assert r.status_code == 400
    assert r.json['slots'][0]['last'] == 'Empty'
    assert writes == []


def test_speakers_can_be_named(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    httpserver.expect_request("/v1/speakerstate", method="GET").respond_with_json({'speakers': SPEAKERS})
    client = make_client(httpserver, tmp_path, speakers=['sub 1', 'Front Sub', 16])

    r = load(client)

    assert r.status_code == 200
    assert {w['speakerId'] for w in writes} == {'4', '15', '16'}


def test_unknown_speaker_name_fails_the_load(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    httpserver.expect_request("/v1/speakerstate", method="GET").respond_with_json({'speakers': SPEAKERS})
    client = make_client(httpserver, tmp_path, speakers=['Sub 9'])

    r = load(client)

    assert r.status_code == 500
    assert r.json['slots'][0]['last'] == 'ERROR'
    assert writes == []


def test_only_configured_bands_are_written(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    client = make_client(httpserver, tmp_path, shelfBand=None, peakBands=[8, 9, 10, 11, 12, 13, 14, 15])

    r = load(client)

    assert r.status_code == 200
    assert {w['eqId'] for w in writes} == {8, 9, 10, 11, 12, 13, 14, 15}


def test_min_frequency_is_respected(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    client = make_client(httpserver, tmp_path, minFrequency=18)

    r = load(client)

    assert r.status_code == 200
    assert min(w['frequency'] for w in writes) >= 18.0


@pytest.mark.parametrize('band_cfg,message', [
    ({'shelfBand': 2}, 'shelfBand must be 1'),
    ({'peakBands': [16]}, 'peakBands must be peaking bands'),
    ({'peakBands': [1]}, 'peakBands must be peaking bands'),
    ({'peakBands': [17]}, 'peakBands must be peaking bands'),
    ({'peakBands': [2, 2]}, 'duplicates'),
    ({'shelfBand': None, 'peakBands': []}, 'at least one band'),
])
def test_rejects_bad_band_config(band_cfg, message):
    with pytest.raises(ValueError, match=message):
        BandConfig(band_cfg)


def test_assign_fills_unused_bands_with_flat_filters():
    result = peqfit.FitResult(peqfit.Filter(peqfit.LOW_SHELF, 25.0, 6.0, 0.7),
                              [peqfit.Filter(peqfit.PEAKING, 30.0, -2.0, 3.0)], 0.0, True)

    writes = BandConfig({'peakBands': [9, 10]}).assign(result)

    assert writes[1] == peqfit.Filter(peqfit.LOW_SHELF, 25.0, 6.0, 0.7)
    assert writes[9] == peqfit.Filter(peqfit.PEAKING, 30.0, -2.0, 3.0)
    assert writes[10].gain == 0.0


def test_resolves_url_from_config():
    assert resolve_url({'ip': '192.0.2.10'}) == 'http://192.0.2.10:8080'
    assert resolve_url({'ip': '192.0.2.10:9000/'}) == 'http://192.0.2.10:9000'
    assert resolve_url({'ip': 'https://hyperion.example'}) == 'https://hyperion.example:8080'
    assert resolve_url({'url': 'http://hyperion.example:8080/'}) == 'http://hyperion.example:8080'
    with pytest.raises(ValueError, match='url or ip'):
        resolve_url({})


def test_rejects_missing_speakers(httpserver, tmp_path):
    with pytest.raises(ValueError, match='speakers'):
        main.create_app(HyperionSpyConfig(httpserver.host, httpserver.port, tmp_path, speakers=[]))


def test_example_config_creates_a_device(tmp_path):
    example = os.path.join(os.path.dirname(__file__), '..', 'examples', 'ezbeq_hyperion.yml')
    with open(example) as f:
        devices = yaml.safe_load(f)['devices']

    device = Hyperion('hyperion', str(tmp_path), devices['hyperion'], None, None)

    assert device.device_type == 'hyperion'


class FakeState:
    """
    A Hyperion whose power state and active input the test controls, or makes unreachable.
    """

    def __init__(self):
        self.power = '1'
        self.input_id = 1
        self.reachable = True

    def power_on(self) -> bool:
        self.__check()
        return self.power == '1'

    def active_input(self) -> str:
        self.__check()
        return str(self.input_id)

    def __check(self):
        if not self.reachable:
            raise requests.ConnectionError('unreachable')


def test_watcher_reports_power_and_input_changes():
    state = FakeState()
    changes = []
    watcher = StateWatcher(state, 1.0, changes.append)

    watcher.poll()
    assert changes == [], 'the first reading only sets the baseline'

    state.power = '0'
    watcher.poll()
    state.input_id = 2
    watcher.poll()
    watcher.poll()

    assert changes == ['power state', 'active input']


def test_watcher_reports_a_change_made_while_unreachable():
    state = FakeState()
    changes = []
    watcher = StateWatcher(state, 1.0, changes.append)
    watcher.poll()

    state.reachable = False
    with pytest.raises(requests.ConnectionError):
        watcher.poll()
    state.power = '0'
    state.input_id = 2
    state.reachable = True
    watcher.poll()

    assert changes == ['power state and active input']


def test_autoclear_clears_loaded_beq_when_the_hyperion_powers_off(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    current = expect_state(httpserver)
    device = make_autoclear_device(httpserver, tmp_path)
    try:
        device.load_filter(SLOT_ID, ENTRY)
        assert wait_for(lambda: device.state().slot.last == 'Manual')
        writes.clear()

        current['state'] = '0'

        assert wait_for(lambda: device.state().slot.last == 'Empty')
        assert writes and all(w['gain'] == 0.0 for w in writes)
    finally:
        device.stop()


def test_autoclear_clears_loaded_beq_when_the_input_changes(httpserver, tmp_path):
    expect_band_writes(httpserver)
    current = expect_state(httpserver)
    device = make_autoclear_device(httpserver, tmp_path)
    try:
        device.load_filter(SLOT_ID, ENTRY)
        time.sleep(0.2)

        current['inputId'] = 2

        assert wait_for(lambda: device.state().slot.last == 'Empty')
    finally:
        device.stop()


def test_autoclear_leaves_an_empty_slot_alone(httpserver, tmp_path):
    writes = expect_band_writes(httpserver)
    current = expect_state(httpserver)
    device = make_autoclear_device(httpserver, tmp_path)
    try:
        time.sleep(0.2)
        current['state'] = '0'
        time.sleep(0.3)

        assert writes == []
    finally:
        device.stop()


def test_active_input_must_be_reported(httpserver, tmp_path):
    httpserver.expect_request('/api/atlas/input/active', method='GET').respond_with_json({'active': True})
    from ezbeq.hyperion import HyperionApi
    api = HyperionApi(f'http://{httpserver.host}:{httpserver.port}', 5)

    with pytest.raises(HyperionError, match='active input'):
        api.active_input()


def test_rejects_bad_autoclear_interval(httpserver, tmp_path):
    with pytest.raises(ValueError, match='autoclearInterval'):
        main.create_app(HyperionSpyConfig(httpserver.host, httpserver.port, tmp_path,
                                          autoclear=True, autoclearInterval=0))


def load(client):
    return client.put(f"/api/1/devices/master/filter/{SLOT_ID}",
                      data=json.dumps({'entryId': '123456_0'}),
                      content_type='application/json')


def make_client(httpserver, tmp_path, **device_cfg):
    app, _ws = main.create_app(HyperionSpyConfig(httpserver.host, httpserver.port, tmp_path, **device_cfg))
    return app.test_client()


def expect_band_writes(httpserver) -> list[dict]:
    """
    Acts as the Hyperion's band endpoint, echoing each write back the way the real device does.
    """
    writes = []

    def handler(request):
        body = request.get_json()
        writes.append(body)
        echo = {k: body[k] for k in ('speakerId', 'eqId', 'frequency', 'gain', 'q', 'type') if k in body}
        return Response(json.dumps(echo), status=200, content_type='application/json')

    httpserver.expect_request("/v1/speaker/eq", method="POST").respond_with_handler(handler)
    return writes


def as_filter(write: dict) -> peqfit.Filter:
    kind = peqfit.LOW_SHELF if write['eqId'] == 1 else peqfit.PEAKING
    return peqfit.Filter(kind, write['frequency'], write['gain'], write['q'])


def typed_filter(write: dict) -> peqfit.Filter:
    kind = {'LS': peqfit.LOW_SHELF, 'PK': peqfit.PEAKING, 'HS': peqfit.HIGH_SHELF}[write['type']]
    return peqfit.Filter(kind, write['frequency'], write['gain'], write['q'])


def expect_state(httpserver) -> dict:
    """
    Acts as the Hyperion's power and active input endpoints; the returned dict changes what they report.
    """
    current = {'state': '1', 'inputId': 1}
    httpserver.expect_request('/v1/power', method='GET').respond_with_handler(
        lambda _: Response(json.dumps({'state': current['state']}), content_type='application/json'))
    httpserver.expect_request('/api/atlas/input/active', method='GET').respond_with_handler(
        lambda _: Response(json.dumps({'inputId': current['inputId'], 'input': 'HDMI 1'}),
                           content_type='application/json'))
    return current


def wait_for(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def make_autoclear_device(httpserver, tmp_path) -> Hyperion:
    cfg = {
        'url': f'http://{httpserver.host}:{httpserver.port}',
        'speakers': [4],
        'autoclear': True,
        'autoclearInterval': 0.05,
    }
    return Hyperion('master', str(tmp_path), cfg, CapturingWsServer(), None)
