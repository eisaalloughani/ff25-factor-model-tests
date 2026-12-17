"""Run the full pipeline: download, parse, GRS, Fama-MacBeth, figure."""

from ff25_tests import fama_macbeth, figure, grs
from ff25_tests.clean import build_processed
from ff25_tests.download import download_all


def main() -> None:
    download_all()
    build_processed()
    grs.main()
    print()
    fama_macbeth.main()
    figure.main()


if __name__ == "__main__":
    main()
