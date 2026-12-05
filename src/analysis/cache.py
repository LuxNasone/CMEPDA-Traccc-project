"""Cache of the analysis results, so that only what changed is recomputed.

Every cached item is identified by a *name* (e.g. ``reco/gpu_layers6_run500``)
and stored with a *key*, the hash of everything it depends on:

- the input files: their relative paths, sizes and modification times
  (`fingerprint`), so that a new or rewritten file changes the key without
  reading its content;
- the options of the analysis;
- the source code of the functions that compute it (`source_hash`), so that
  a change of the analysis invalidates the results it made.

`Cache.load` returns the stored value only if the stored key is the one asked
for; otherwise the item is recomputed and `Cache.store` overwrites it. Items
are kept under their name, not under their key, so stale results do not pile
up on disk.

The values are written with `pickle`: the cache is a local folder written and
read by the same user, never a file received from somewhere else.
"""

import fnmatch
import hashlib
import inspect
import json
import logging
import os
import pickle
from pathlib import Path

LOGGER = logging.getLogger(__name__)

## Version of the format of the cache files: bump it to drop all of them
CACHE_FORMAT = 1


def digest(*parts):
    """Short, stable hash of JSON-serializable objects.

    Parameters
    ----------
    *parts
        Objects to hash (dicts, lists, strings, numbers); paths and other
        objects are turned into strings.

    Returns
    -------
    str
        16 hexadecimal characters.

    Examples
    --------
    >>> digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    True
    """
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def fingerprint(folder, pattern="*"):
    """Hash of the files of a folder that match a pattern, without reading them.

    The relative path, size and modification time of every file enter the
    hash: adding, removing, rewriting or touching a file changes it.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder to scan (not recursively, unless the pattern has ``**``).
    pattern : str, optional
        Glob pattern of the files.

    Returns
    -------
    str
        The hash; the one of an empty list if the folder does not exist.
    """
    folder = Path(folder)
    entries = []
    if "/" in pattern or "**" in pattern:
        for path in folder.glob(pattern):
            if path.is_file():
                stat = path.stat()
                entries.append((path.relative_to(folder).as_posix(), stat.st_size,
                                stat.st_mtime_ns))
    elif folder.is_dir():
        # Flat pattern: os.scandir is much faster than glob on folders with
        # thousands of event files
        with os.scandir(folder) as scan:
            for entry in scan:
                if fnmatch.fnmatchcase(entry.name, pattern) and entry.is_file():
                    stat = entry.stat()
                    entries.append((entry.name, stat.st_size, stat.st_mtime_ns))
    return digest(sorted(entries))


def source_hash(*objects):
    """Hash of the source code of functions, classes or modules.

    Parameters
    ----------
    *objects
        Python objects whose source is available.

    Returns
    -------
    str
    """
    return digest([inspect.getsource(obj) for obj in objects])


class Cache:
    """Folder of cached results, one pickle file per item.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder of the cache, created if missing.
    enabled : bool, optional
        If False, `load` always misses (everything is recomputed) but the
        results are still stored, so the next run can use them.
    """

    def __init__(self, root, enabled=True):
        self.root = Path(root)
        self.enabled = enabled
        self.hits = []
        self.misses = []

    def path(self, name):
        """File of an item.

        Parameters
        ----------
        name : str
            Name of the item; ``/`` makes subfolders.

        Returns
        -------
        pathlib.Path
        """
        return self.root / f"{name}.pkl"

    def stored_key(self, name):
        """Key of the stored version of an item, without loading its value.

        Parameters
        ----------
        name : str

        Returns
        -------
        str or None
            ``None`` if the item is not stored or unreadable.
        """
        try:
            with open(self.path(name), "rb") as file:
                header = pickle.load(file)
        except Exception:  # pylint: disable=broad-exception-caught
            return None
        if not isinstance(header, dict) or header.get("format") != CACHE_FORMAT:
            return None
        return header.get("key")

    def is_fresh(self, name, key):
        """Tell whether the stored item has the given key.

        Parameters
        ----------
        name, key : str

        Returns
        -------
        bool
        """
        return self.enabled and self.stored_key(name) == key

    def load(self, name, key):
        """Value of an item, if it is stored with the given key.

        Parameters
        ----------
        name, key : str

        Returns
        -------
        object or None
            The value, ``None`` on a miss; always ``None`` if the cache is
            disabled (see `read`).
        """
        if not self.enabled:
            self.misses.append(name)
            return None
        return self.read(name, key)

    def read(self, name, key):
        """Value of an item stored with the given key, even if the cache is disabled.

        Used to read back what was stored in the same run.

        Parameters
        ----------
        name, key : str

        Returns
        -------
        object or None
        """
        try:
            with open(self.path(name), "rb") as file:
                header = pickle.load(file)
                if (not isinstance(header, dict) or header.get("format") != CACHE_FORMAT
                        or header.get("key") != key):
                    self.misses.append(name)
                    return None
                value = pickle.load(file)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # Unpickling can raise anything, e.g. a TypeError when the item
            # was written by another version of pandas: recompute it.
            if not isinstance(error, (OSError, EOFError)):
                LOGGER.warning("%s unreadable in cache, recomputing: %s", name, error)
            self.misses.append(name)
            return None
        self.hits.append(name)
        return value

    def store(self, name, key, value):
        """Store an item, replacing the old version.

        The file is written next to its final place and then renamed, so an
        interrupted run never leaves a half-written item.

        Parameters
        ----------
        name, key : str
        value : object
            Anything picklable.

        Returns
        -------
        bool
            False if the value could not be pickled (nothing is stored).
        """
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        try:
            with open(tmp, "wb") as file:
                pickle.dump({"format": CACHE_FORMAT, "key": key}, file)
                pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError) as error:
            LOGGER.warning("%s not cached: %s", name, error)
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, path)
        return True

    def get(self, name, key, compute):
        """Value of an item: from the cache, or computed and stored.

        Parameters
        ----------
        name, key : str
        compute : callable
            Called without arguments on a miss.

        Returns
        -------
        object
        """
        value = self.load(name, key)
        if value is None:
            value = compute()
            self.store(name, key, value)
        return value
