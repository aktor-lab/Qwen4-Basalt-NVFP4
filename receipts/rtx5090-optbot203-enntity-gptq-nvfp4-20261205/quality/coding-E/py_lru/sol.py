class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        from collections import OrderedDict
        self.order = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        self.order.move_to_end(key)
        return self.cache[key]

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.order.move_to_end(key)
        elif len(self.cache) >= self.capacity:
            oldest, _ = self.order.popitem(last=False)
            del self.cache[oldest]
        self.cache[key] = value
        self.order[key] = None


c=LRUCache(2)
c.put(1,1);c.put(2,2)
assert c.get(1)==1
c.put(3,3)
assert c.get(2)==-1
c.put(4,4)
assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4
print('OK')
