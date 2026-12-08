from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "2026年度.xlsx"
OUTPUT = ROOT / "analysis_output"

MONTHS_2023 = [
    "2212",
    "2301",
    "2302",
    "2303",
    "2304",
    "2305",
    "2306",
    "2307",
    "2308",
    "2309",
    "2310",
    "2311",
]
MONTHS_2026 = [
    "2512",
    "2601",
    "2602",
    "2603",
    "2604",
    "2605",
    "2606",
    "2607",
    "2608",
    "2609",
    "2610",
    "2611",
]
MONTH_ORDER = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

COLUMNS_14 = [
    "video_id",
    "rank",
    "views",
    "comments",
    "mylists",
    "likes",
    "score",
    "title",
    "posted_at",
    "genre",
    "tags",
    "user_id",
    "user_name",
    "duration",
]
COLUMNS_13 = COLUMNS_14[:-1]
NUMERIC_COLUMNS = ["rank", "views", "comments", "mylists", "likes", "score"]


def clean_number(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def load_workbook_sheet(sheet: str, period: str) -> pd.DataFrame:
    frame = pd.read_excel(INPUT, sheet_name=sheet, header=None, engine="openpyxl")
    if frame.shape[1] == 14:
        frame.columns = COLUMNS_14
    elif frame.shape[1] == 13:
        frame.columns = COLUMNS_13
        frame["duration"] = pd.NA
    else:
        raise ValueError(f"{sheet}: expected 13 or 14 columns, found {frame.shape[1]}")

    for column in NUMERIC_COLUMNS:
        frame[column] = clean_number(frame[column])

    missing_numeric = frame[NUMERIC_COLUMNS].isna().any(axis=1)
    if missing_numeric.any():
        rows = (missing_numeric[missing_numeric].index + 1).tolist()
        raise ValueError(f"{sheet}: non-numeric values in required columns at rows {rows}")

    frame["ym"] = sheet
    frame["month"] = int(sheet[2:])
    frame["period"] = period
    return frame


def load_period(sheets: list[str], period: str) -> pd.DataFrame:
    return pd.concat(
        [load_workbook_sheet(sheet, period) for sheet in sheets],
        ignore_index=True,
    )


def summarize(frame: pd.DataFrame) -> pd.Series:
    views = frame["views"].astype(float)
    likes = frame["likes"].astype(float)
    mylists = frame["mylists"].astype(float)
    comments = frame["comments"].astype(float)
    safe_views = views.replace(0, np.nan)

    return pd.Series(
        {
            "作品数": len(frame),
            "ユニーク投稿者数": frame["user_id"].nunique(),
            "再生数合計": views.sum(),
            "再生数平均": views.mean(),
            "再生数中央値": views.median(),
            "再生数最大": views.max(),
            "コメント合計": comments.sum(),
            "コメント中央値": comments.median(),
            "マイリス合計": mylists.sum(),
            "マイリス中央値": mylists.median(),
            "いいね合計": likes.sum(),
            "いいね中央値": likes.median(),
            "スコア合計": frame["score"].sum(),
            "スコア中央値": frame["score"].median(),
            "いいね率(合計ベース)%": likes.sum() / views.sum() * 100,
            "マイリス率(合計ベース)%": mylists.sum() / views.sum() * 100,
            "コメント率(合計ベース)%": comments.sum() / views.sum() * 100,
            "いいね率(中央値)%": (likes / safe_views * 100).median(),
            "マイリス率(中央値)%": (mylists / safe_views * 100).median(),
        }
    )


def compare_summaries(
    before: pd.DataFrame, after: pd.DataFrame, before_name: str, after_name: str
) -> pd.DataFrame:
    comparison = pd.DataFrame(
        {before_name: summarize(before), after_name: summarize(after)}
    )
    comparison["増減率(%)"] = (
        (comparison[after_name] - comparison[before_name])
        / comparison[before_name]
        * 100
    )
    return comparison


def score_regression(frame: pd.DataFrame) -> dict[str, float]:
    design = np.column_stack(
        [
            frame["views"].to_numpy(dtype=float),
            frame["comments"].to_numpy(dtype=float),
            frame["mylists"].to_numpy(dtype=float),
            frame["likes"].to_numpy(dtype=float),
            np.ones(len(frame)),
        ]
    )
    target = frame["score"].to_numpy(dtype=float)
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    errors = target - design @ coefficients
    return {
        "views": float(coefficients[0]),
        "comments": float(coefficients[1]),
        "mylists": float(coefficients[2]),
        "likes": float(coefficients[3]),
        "intercept": float(coefficients[4]),
        "max_abs_error": float(np.max(np.abs(errors))),
    }


def monthly_comparison(df23: pd.DataFrame, df26: pd.DataFrame) -> pd.DataFrame:
    monthly_23 = (
        df23.groupby("month")
        .agg(
            作品数_23=("video_id", "count"),
            再生合計_23=("views", "sum"),
            再生中央値_23=("views", "median"),
        )
        .reindex(MONTH_ORDER)
    )
    monthly_26 = (
        df26.groupby("month")
        .agg(
            作品数_26=("video_id", "count"),
            再生合計_26=("views", "sum"),
            再生中央値_26=("views", "median"),
        )
        .reindex(MONTH_ORDER)
    )
    return pd.concat([monthly_23, monthly_26], axis=1)


def creator_analysis(
    df23: pd.DataFrame, df26: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[object]]:
    creators_23 = set(df23["user_id"].unique())
    creators_26 = set(df26["user_id"].unique())
    retained = creators_23 & creators_26
    churned = creators_23 - creators_26
    new = creators_26 - creators_23

    dynamics = pd.DataFrame(
        [
            ("2023年度投稿者数", len(creators_23), np.nan),
            ("2026年度投稿者数", len(creators_26), np.nan),
            (
                "継続投稿者（2023年度比）",
                len(retained),
                len(retained) / len(creators_23) * 100,
            ),
            (
                "継続投稿者（2026年度比）",
                len(retained),
                len(retained) / len(creators_26) * 100,
            ),
            ("離脱投稿者", len(churned), len(churned) / len(creators_23) * 100),
            ("新規/復帰投稿者", len(new), len(new) / len(creators_26) * 100),
        ],
        columns=["指標", "件数", "率(%)"],
    )

    labeled_26 = df26.assign(
        creator_type=df26["user_id"].map(
            lambda user_id: "継続" if user_id in retained else "新規/復帰"
        )
    )
    breakdown = labeled_26.groupby("creator_type").agg(
        投稿者数=("user_id", "nunique"),
        作品数=("video_id", "count"),
        再生数合計=("views", "sum"),
        再生数中央値=("views", "median"),
        上位20入賞数=("rank", lambda values: (values <= 20).sum()),
    )
    breakdown["作品シェア(%)"] = breakdown["作品数"] / len(df26) * 100
    breakdown["再生シェア(%)"] = (
        breakdown["再生数合計"] / df26["views"].sum() * 100
    )

    concentration_rows = []
    for period, frame in (("2023年度", df23), ("2026年度", df26)):
        post_counts = frame.groupby("user_id").size().sort_values(ascending=False)
        view_counts = (
            frame.groupby("user_id")["views"].sum().sort_values(ascending=False)
        )
        top_count = max(1, int(len(post_counts) * 0.1))
        concentration_rows.append(
            {
                "period": period,
                "平均投稿数/人": len(frame) / len(post_counts),
                "1作品のみ投稿者比率(%)": (post_counts == 1).mean() * 100,
                "上位10%投稿者の作品シェア(%)": (
                    post_counts.iloc[:top_count].sum() / len(frame) * 100
                ),
                "上位10%投稿者の再生シェア(%)": (
                    view_counts.iloc[:top_count].sum() / frame["views"].sum() * 100
                ),
            }
        )
    concentration = pd.DataFrame(concentration_rows)
    return dynamics, breakdown, concentration, retained


def view_distribution(df23: pd.DataFrame, df26: pd.DataFrame) -> pd.DataFrame:
    bins = [-1, 50, 100, 300, 500, 1000, 3000, np.inf]
    labels = ["0-50", "51-100", "101-300", "301-500", "501-1000", "1001-3000", "3001+"]
    counts_23 = pd.cut(df23["views"], bins=bins, labels=labels).value_counts().sort_index()
    counts_26 = pd.cut(df26["views"], bins=bins, labels=labels).value_counts().sort_index()
    return pd.DataFrame(
        {
            "2023件数": counts_23,
            "2023構成比(%)": counts_23 / len(df23) * 100,
            "2026件数": counts_26,
            "2026構成比(%)": counts_26 / len(df26) * 100,
        }
    )


def normalized_tag_counts(frame: pd.DataFrame) -> Counter[str]:
    counts: Counter[str] = Counter()
    for raw_tags in frame["tags"].dropna():
        seen: set[str] = set()
        for raw_tag in str(raw_tags).replace("\\n", "\n").split("\n"):
            tag = raw_tag.strip().lstrip("★").lower()
            if tag and tag not in seen:
                counts[tag] += 1
                seen.add(tag)
    return counts


def tag_comparison(df23: pd.DataFrame, df26: pd.DataFrame) -> pd.DataFrame:
    tags_23 = normalized_tag_counts(df23)
    tags_26 = normalized_tag_counts(df26)
    rows = []
    for tag in set(tags_23) | set(tags_26):
        count_23 = tags_23[tag]
        count_26 = tags_26[tag]
        if count_23 >= 10 or count_26 >= 10:
            share_23 = count_23 / len(df23) * 100
            share_26 = count_26 / len(df26) * 100
            rows.append(
                {
                    "tag": tag,
                    "count_2023": count_23,
                    "share_2023(%)": share_23,
                    "count_2026": count_26,
                    "share_2026(%)": share_26,
                    "share_diff(pt)": share_26 - share_23,
                }
            )
    return pd.DataFrame(rows).sort_values("count_2026", ascending=False)


def collab_analysis(df23: pd.DataFrame, df26: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, frame in (("2023年度", df23), ("2026年度", df26)):
        is_collab = frame["tags"].fillna("").str.contains("合作", regex=False) | frame[
            "title"
        ].fillna("").str.contains("合作", regex=False)
        rows.append(
            {
                "period": period,
                "合作作品数": int(is_collab.sum()),
                "作品比率(%)": is_collab.mean() * 100,
                "合作再生シェア(%)": (
                    frame.loc[is_collab, "views"].sum() / frame["views"].sum() * 100
                ),
            }
        )
    return pd.DataFrame(rows)


def aggregate_checks(df26: pd.DataFrame) -> pd.DataFrame:
    monthly = pd.read_excel(INPUT, sheet_name="集計", header=None, engine="openpyxl")
    header = monthly.iloc[1]
    months = [str(int(value)) for value in header.iloc[2:].dropna()]
    rows = []
    metric_functions = {
        "作品数": lambda frame: len(frame),
        "再生数合計": lambda frame: frame["views"].sum(),
        "再生数中央値": lambda frame: frame["views"].median(),
    }
    for row_index, metric in ((2, "作品数"), (3, "再生数合計"), (4, "再生数中央値")):
        values = monthly.iloc[row_index, 2 : 2 + len(months)].tolist()
        for month, aggregate_value in zip(months, values, strict=True):
            actual = float(metric_functions[metric](df26.loc[df26["ym"] == month]))
            expected = float(aggregate_value)
            rows.append(
                {
                    "metric": metric,
                    "month": month,
                    "actual": actual,
                    "aggregate_sheet": expected,
                    "match": actual == expected,
                }
            )
    return pd.DataFrame(rows)


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    frame.to_csv(OUTPUT / filename, encoding="utf-8-sig")


def build_report(
    overall: pd.DataFrame,
    monthly: pd.DataFrame,
    dynamics: pd.DataFrame,
    creator_breakdown: pd.DataFrame,
    tags: pd.DataFrame,
    regressions: pd.DataFrame,
    collabs: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> str:
    matched = int(aggregate["match"].sum())
    top_tags = tags.sort_values("count_2026", ascending=False).head(15)
    return f"""# 2026年度.xlsx 再現分析

## 入力データについて

`chat.txt` で参照された2023年度元データは714作品（2023年4月は101作品）でした。
今回のExcelでは2023年4月のKinoko氏による大量投稿49作品が既に除外されており、
2023年度は665作品（2023年4月は52作品）です。2026年度は472作品です。

## 主要結果

{overall.reset_index(names="指標").round(2).to_markdown(index=False)}

## 月別

{monthly.to_markdown(index=True)}

## 投稿者

{dynamics.to_markdown(index=False)}

2026年度の継続投稿者は投稿者数では少数派ですが、再生数と上位20枠では過半を占めています。

{creator_breakdown.round(2).to_markdown(index=True)}

## タグ

2026年度の作品比率が高いタグです。

{top_tags.round(2).to_markdown(index=False)}

## スコア推定

{regressions.round(4).to_markdown(index=False)}

両年度とも、スコアは概ね
`再生数 + コメント×約0.4 + マイリス×50 + いいね×50`
で説明できます。

## 合作

{collabs.round(2).to_markdown(index=False)}

## 再現チェック

2026年度の月別「作品数・再生数合計・再生数中央値」は、
Excelの集計シートと `{matched}/{len(aggregate)}` 項目一致しました。
"""


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Input workbook not found: {INPUT}")

    OUTPUT.mkdir(exist_ok=True)

    df23 = load_period(MONTHS_2023, "2023年度")
    df26 = load_period(MONTHS_2026, "2026年度")

    if len(df23) != 665:
        raise ValueError(f"Expected 665 records after the supplied 49-row exclusion, got {len(df23)}")
    if len(df26) != 472:
        raise ValueError(f"Expected 472 records for 2026年度, got {len(df26)}")

    overall = compare_summaries(df23, df26, "2023年度", "2026年度")
    top20 = compare_summaries(
        df23.loc[df23["rank"] <= 20],
        df26.loc[df26["rank"] <= 20],
        "2023年度(月間上位20)",
        "2026年度(月間上位20)",
    )
    monthly = monthly_comparison(df23, df26)
    dynamics, creator_breakdown, concentration, retained = creator_analysis(df23, df26)
    distributions = view_distribution(df23, df26)
    tags = tag_comparison(df23, df26)
    collabs = collab_analysis(df23, df26)
    regressions = pd.DataFrame(
        [
            {"period": "2023年度", **score_regression(df23)},
            {"period": "2026年度", **score_regression(df26)},
        ]
    )
    aggregate = aggregate_checks(df26)
    genre = pd.DataFrame(
        {
            "2023(%)": df23["genre"].fillna("未設定").value_counts(normalize=True) * 100,
            "2026(%)": df26["genre"].fillna("未設定").value_counts(normalize=True) * 100,
        }
    ).fillna(0)

    write_csv(overall, "overall_comparison.csv")
    write_csv(top20, "top20_comparison.csv")
    write_csv(monthly, "monthly_comparison.csv")
    write_csv(dynamics, "creator_dynamics.csv")
    write_csv(creator_breakdown, "creator_2026_breakdown.csv")
    write_csv(concentration, "creator_concentration.csv")
    write_csv(distributions, "views_distribution.csv")
    write_csv(tags, "tag_comparison.csv")
    write_csv(regressions, "score_regressions.csv")
    write_csv(collabs, "collab_comparison.csv")
    write_csv(aggregate, "aggregate_checks.csv")
    write_csv(genre, "genre_distribution.csv")

    report = build_report(
        overall,
        monthly,
        dynamics,
        creator_breakdown,
        tags,
        regressions,
        collabs,
        aggregate,
    )
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")

    summary = {
        "input_workbook": str(INPUT),
        "record_counts": {
            "2023年度": len(df23),
            "2026年度": len(df26),
        },
        "supplied_exclusion": {
            "excluded_creator": "Kinoko",
            "excluded_works": 49,
            "chat_2023_records": 714,
            "workbook_2023_records": len(df23),
            "chat_2304_records": 101,
            "workbook_2304_records": int((df23["ym"] == "2304").sum()),
        },
        "creator_overlap": len(retained),
        "aggregate_checks": {
            "matched": int(aggregate["match"].sum()),
            "total": len(aggregate),
        },
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if not bool(aggregate["match"].all()):
        failures = aggregate.loc[~aggregate["match"]].to_dict(orient="records")
        raise ValueError(f"Aggregate-sheet verification failed: {failures}")

    print(report)


if __name__ == "__main__":
    main()
