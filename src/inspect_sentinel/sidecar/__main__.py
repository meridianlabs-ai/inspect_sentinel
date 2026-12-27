from ._serve import serve_command


def main() -> None:
    serve_command.main(prog_name="python -m inspect_sentinel.sidecar")


if __name__ == "__main__":
    main()
