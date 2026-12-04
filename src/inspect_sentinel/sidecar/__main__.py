from ._serve import (
    handler_from_arguments,
    parse_arguments,
    reserve_standard_output,
    serve,
)


def main() -> None:
    arguments = parse_arguments()
    # before the sentinel, and any code of its, is loaded
    entries = reserve_standard_output() if arguments.record_log == "stdout" else None
    serve(handler_from_arguments(arguments, record_log_stream=entries), arguments)


if __name__ == "__main__":
    main()
