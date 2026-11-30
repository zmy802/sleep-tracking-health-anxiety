from analysis.core import ANALYSIS_DATA, ROOT, prepare_analysis_data, survey_source


def main():
    print(f"问卷来源 {survey_source().relative_to(ROOT).as_posix()}", flush=True)
    data, flow = prepare_analysis_data()
    ANALYSIS_DATA.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(ANALYSIS_DATA, index=False, encoding="utf-8-sig")
    counts = flow.set_index("Sample")["n"]
    all_responses, current_users, core_sample = counts[["All responses", "Current users", "Core analytic sample"]]
    print(f"答卷 {all_responses} 份 · 当前使用者 {current_users} 人 · 纳入分析 {core_sample} 人")
    print(f"预处理结果 {ANALYSIS_DATA.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
