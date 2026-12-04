"""Live table formatting: fixed widths, empty cells, header first."""

from gsm.gsmdec.lapdm import LapdmFrame
from gsm.gsmdec.receiver import DecodedMessage
from gsm.gsmdec.sch import SchInfo
from gsm.live_gsm import TABLE_COLUMNS, table_batch, table_header, table_row

WIDTH = sum(width for _name, width, _align in TABLE_COLUMNS) + \
    2 * (len(TABLE_COLUMNS) - 1)


def _sch_message() -> DecodedMessage:
    return DecodedMessage(
        channel="SCH", slot=3, frame_index=7, frame_number=1234567,
        sch=SchInfo(t1=1685, t2=14, t3=41, t3p=41, ncc=5, bcc=7,
                    frame_number=1234567, bsic=47),
    )


def _xcch_message() -> DecodedMessage:
    lap = LapdmFrame(
        raw=bytes.fromhex("06210005f425b264a2"),
        format="Bbis", sapi=0, payload=bytes.fromhex("06210005f425b264a2"),
        message_name="PAGING REQUEST TYPE 1",
        fields={"identities": [{"tmsi_hex": "25b264a2"}]},
    )
    return DecodedMessage(
        channel="xCCH", slot=0, frame_index=12, frame_number=2234454,
        tsc=7, lapdm=lap, flags={"timeslot": 0, "block_kind": "CCCH"},
    )


def test_header_is_a_full_width_row():
    assert len(table_header()) == WIDTH
    assert table_header().startswith("slot")
    for name, _width, _align in TABLE_COLUMNS:
        assert name in table_header()


def test_every_row_has_the_same_width():
    rows = [table_row(_sch_message()), table_row(_xcch_message())]
    assert {len(row) for row in rows} == {WIDTH}


def test_missing_entries_stay_empty():
    row = table_row(_sch_message())
    # SCH carries no training sequence and no logical-channel block, so both
    # cells must be blank rather than filled with a placeholder.
    slot_w, fn_w, tsc_w = (width for _n, width, _a in TABLE_COLUMNS[:3])
    tsc_cell = row[slot_w + 2 + fn_w + 2:slot_w + 2 + fn_w + 2 + tsc_w]
    assert tsc_cell.strip() == ""
    assert "SCH" in row
    assert "BSIC=47" in row


def test_cells_are_truncated_to_the_column_width():
    lap = LapdmFrame(
        raw=b"", format="Bbis", payload=bytes(range(60)),
        message_name="X" * 80,
    )
    msg = DecodedMessage(channel="xCCH", slot=0, frame_index=0,
                         frame_number=1, tsc=7, lapdm=lap,
                         flags={"block_kind": "CCCH"})
    row = table_row(msg)
    assert len(row) == WIDTH
    message_width = TABLE_COLUMNS[5][1]
    start = sum(w for _n, w, _a in TABLE_COLUMNS[:5]) + 2 * 5
    assert row[start:start + message_width].endswith("...")


def test_columns_match_header_order():
    names = [name for name, _width, _align in TABLE_COLUMNS]
    assert names == ["slot", "fn", "tsc", "chan", "block", "message", "info"]


def test_first_batch_does_not_repeat_the_heading():
    rows = [table_row(_sch_message())]
    assert table_batch(rows, header_pending=False) == rows


def test_heading_is_repeated_above_later_batches():
    rows = [table_row(_xcch_message()), table_row(_sch_message())]
    lines = table_batch(rows, header_pending=True)
    assert lines == [table_header()] + rows
    assert len(lines[0]) == WIDTH
    assert {len(line) for line in lines} == {WIDTH}


def test_empty_batch_prints_nothing():
    assert table_batch([], header_pending=True) == []
