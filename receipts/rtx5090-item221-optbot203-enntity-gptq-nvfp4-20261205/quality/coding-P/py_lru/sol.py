class LRUCache:
    """Least Recently Used cache with O(1) get and put.

    Uses an insertion-ordered dict: keys are moved to the end on access,
    and the first item is popped when the cache exceeds its capacity.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._data: dict = {}

    def get(self, key):
        """Return the value for key, or -1 if key is not present."""
        if key not in self._data:
            return -1
        value = self._data.pop(key)
        self._data[key] = value  # mark as most recently used
        return value

    def put(self, key, value) -> None:
        """Insert or update key, evicting the least recently used key if full."""
        if key in self._data:
            self._data.pop(key)
        elif len(self._data) >= self.capacity:
            self._data.pop(next(iter(self._data)))
        self._data[key] = value

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key) -> bool:
        return key in self._data


c=LRUCache(2)
c.put(1,1);c.put(2,2)
assert c.get(1)==1
c.put(3,3)
assert c.get(2)==-1
c.put(4,4)
assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4
print('OK')
