"""Check that the v2 workbook, CSV data, and portable model agree."""

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from analysis.fatigue_v2 import OUT, ROOT, SOURCE, TREE_FEATURES, prepare
from model.fatigue_v2 import predict_fatigue


NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sheet_rows(book, member, strings):
    root = ET.fromstring(book.read(member))
    rows = []
    for row in root.findall("x:sheetData/x:row", NS):
        values = []
        for cell in row.findall("x:c", NS):
            value = cell.find("x:v", NS)
            if value is None:
                values.append("")
            elif cell.get("t") == "s":
                values.append(strings[int(value.text)])
            else:
                values.append(value.text)
        rows.append(values)
    return rows


def check_sheet(rows, csv_path):
    csv = pd.read_csv(csv_path)
    workbook = pd.DataFrame(rows[1:], columns=rows[0])
    assert workbook.shape == csv.shape
    assert list(workbook.columns) == list(csv.columns)
    for column in csv:
        if pd.api.types.is_numeric_dtype(csv[column]):
            assert np.allclose(pd.to_numeric(workbook[column]), csv[column], equal_nan=True), column
        else:
            assert workbook[column].fillna("").tolist() == csv[column].fillna("").astype(str).tolist(), column


def main():
    with zipfile.ZipFile(ROOT / "social_battery_v2.xlsx") as book:
        strings_root = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.findall(".//x:t", NS))
                   for si in strings_root.findall("x:si", NS)]
        check_sheet(sheet_rows(book, "xl/worksheets/sheet1.xml", strings), SOURCE)
        check_sheet(sheet_rows(book, "xl/worksheets/sheet2.xml", strings), SOURCE.with_name("interactions.csv"))

    data = prepare().set_index(["user_id", "date"])
    results = pd.read_csv(OUT / "test_predictions.csv")
    assert len(results) == 126
    for row in results.itertuples(index=False):
        source = data.loc[(row.user_id, row.date)]
        features = {feature: source[feature] for feature in TREE_FEATURES if feature != "v1_prediction"}
        assert np.isclose(predict_fatigue(features), row.v2_prediction, atol=1e-12)
    print("Workbook matches both CSVs; portable tree matches all 126 held-out predictions.")


if __name__ == "__main__":
    main()
