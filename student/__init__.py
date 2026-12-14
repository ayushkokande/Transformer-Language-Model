import importlib.metadata

try:
    __version__ = importlib.metadata.version("student")
except importlib.metadata.PackageNotFoundError:
    # not installed, e.g. copied as a plain folder onto HF Spaces
    __version__ = "0+local"
