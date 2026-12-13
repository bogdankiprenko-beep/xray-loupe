"""Толерантный разбор JSON-ответа консультанта."""

from xray_loupe.consultant import parse_consultant_json


def test_normal_1000_scale():
    txt = ('{"defects": [{"bbox_2d": [100, 200, 300, 400], "label": "пора", '
           '"confidence": 0.8}], "summary": "есть пора"}')
    dets, s = parse_consultant_json(txt, 480, 480)
    assert len(dets) == 1
    d = dets[0]
    assert (d.x, d.y, d.w, d.h) == (48, 96, 96, 96)
    assert abs(d.confidence - 0.8) < 1e-6
    assert s == "есть пора"


def test_fenced_json_with_chatter():
    txt = 'Вот что я нашёл:\n```json\n{"defects": [{"bbox_2d": [0, 0, 500, 500], "label": "шлак"}]}\n```\nНадеюсь, помог.'
    dets, _ = parse_consultant_json(txt, 400, 200)
    assert len(dets) == 1
    assert dets[0].label == "шлак"


def test_fraction_coords():
    txt = '{"defects": [{"bbox_2d": [0.1, 0.2, 0.2, 0.4], "label": "пора"}], "summary": ""}'
    dets, _ = parse_consultant_json(txt, 400, 200)
    assert len(dets) == 1
    d = dets[0]
    assert (d.x, d.y, d.w, d.h) == (40, 40, 40, 40)


def test_small_coords_always_1000_scale():
    # модель всегда инструктирована на шкалу 0–1000 — «пиксели» не угадываем
    txt = '{"defects": [{"bbox_2d": [10, 10, 50, 40], "label": "включение"}], "summary": "s"}'
    dets, _ = parse_consultant_json(txt, 480, 480)
    assert len(dets) == 1
    assert (dets[0].x, dets[0].y, dets[0].w, dets[0].h) == (4, 4, 20, 15)


def test_swapped_corners_and_percent_confidence():
    txt = '{"defects": [{"bbox_2d": [300, 400, 100, 200], "label": "пора", "confidence": 75}]}'
    dets, _ = parse_consultant_json(txt, 480, 480)
    assert len(dets) == 1
    d = dets[0]
    assert d.w > 0 and d.h > 0
    assert abs(d.confidence - 0.75) < 1e-6


def test_garbage_returns_empty():
    dets, s = parse_consultant_json("Я не нашёл дефектов на этом снимке.", 480, 480)
    assert dets == [] and s == ""


def test_broken_json_returns_empty():
    dets, s = parse_consultant_json('{"defects": [{"bbox_2d": [', 480, 480)
    assert dets == [] and s == ""


def test_empty_and_none():
    assert parse_consultant_json("", 480, 480) == ([], "")
    assert parse_consultant_json(None, 480, 480) == ([], "")


def test_out_of_range_clamped():
    txt = '{"defects": [{"bbox_2d": [-50, -50, 2000, 2000], "label": "x"}], "summary": ""}'
    dets, _ = parse_consultant_json(txt, 400, 300)
    assert len(dets) == 1
    d = dets[0]
    assert 0 <= d.x and d.x + d.w <= 400
    assert 0 <= d.y and d.y + d.h <= 300
