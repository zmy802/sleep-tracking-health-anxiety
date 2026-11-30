if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from analysis import paper
from analysis.output import write_table


def main(*, compact=False):
    write_table(paper.sleep_sensitivity_table(), "table_s3_sleep_quality_sensitivity.csv", compact=compact)


if __name__ == '__main__':
    main()
