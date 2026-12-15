"""Run the actual grouping CLI while rejecting Python socket connections."""

import sys


def reject_network(event: str, args: tuple) -> None:
    if event in {
        "socket.connect",
        "socket.sendto",
        "socket.sendmsg",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
    }:
        raise RuntimeError(f"Unexpected network attempt during grouping ({event})")


if __name__ == "__main__":
    sys.addaudithook(reject_network)
    from lumina_grouping.__main__ import main

    main()
