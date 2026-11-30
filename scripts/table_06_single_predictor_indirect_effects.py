if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from analysis import paper
from analysis.output import write_table


def main(*, compact=False):
    write_table(paper.indirect_table(competitive=False), "table_06_single_predictor_indirect_effects.csv", compact=compact)


if __name__ == '__main__':
    main()
