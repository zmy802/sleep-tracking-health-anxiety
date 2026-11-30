from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK_PATH = ROOT / "data" / "private" / "问卷终.xlsx"
PUBLIC_WORKBOOK_PATH = ROOT / "data" / "问卷答卷_公开版.xlsx"
CSV_PATH = WORKBOOK_PATH.with_name("survey_responses.csv")
FIELDS = {
    0: "record_id",
    6: "gender",
    7: "age",
    10: "device_status",
    12: "use_duration",
    13: "view_frequency",
    15: "prior_sleep_problem",
    36: "subjective_sleep_quality",
    45: "attention_response",
}
for start, count, scale in [
    (16, 3, "inaccuracy"),
    (19, 3, "data_perception_discrepancy"),
    (22, 3, "pursuit_perfect_data"),
    (25, 7, "sleep_data_health_anxiety"),
    (32, 4, "general_anxiety"),
    (37, 8, "daytime_sleepiness"),
]:
    FIELDS.update({start + i: f"{scale}_item_{i + 1}" for i in range(count)})


def read_rows(source, sheet=None):
    from openpyxl import load_workbook

    book = load_workbook(source, read_only=True, data_only=True)
    try:
        work = book[sheet] if sheet else book.worksheets[0]
        records = work.values
        header = next(records, ())
        fields = sorted(FIELDS)
        names = [FIELDS[i] for i in fields]
        if list(header) == names:
            return names, [list(row) for row in records if row[0] is not None]
        if len(header) < 50:
            raise ValueError("The workbook does not match the survey export.")
        offset = int(header[1] == "提交答卷时间")
        if (len(header) != 50 + offset or header[0] != "序号"
                or not str(header[6 + offset]).startswith("1.您的性别")
                or not str(header[45 + offset]).startswith("16.")):
            raise ValueError("The workbook does not match the original 50-column survey export.")
        rows = [[row[i + offset if i else 0] for i in fields] for row in records if row[0] is not None]
        return names, rows
    finally:
        book.close()
