if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from analysis import vif
from analysis.output import write_table


def main(*, compact=False):
    write_table(vif.calculate()[0], "table_s2_fully_adjusted_vif.csv", compact=compact)


if __name__ == '__main__':
    main()
