import socket


def forbid_network(*_args, **_kwargs):
    raise RuntimeError("CPU preflight attempted network access")


socket.socket.connect = forbid_network
socket.socket.connect_ex = forbid_network
socket.create_connection = forbid_network
