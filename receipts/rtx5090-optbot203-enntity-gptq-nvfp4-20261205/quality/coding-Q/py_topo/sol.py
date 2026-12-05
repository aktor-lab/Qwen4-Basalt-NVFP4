def topo_sort(graph):
    """
    Topologically sort a graph.

    Args:
        graph: dict mapping node -> list of nodes it depends on.
               e.g. {"C": ["A", "B"], "A": [], "B": []}
               means C depends on A and B, so A and B must come before C.

    Returns:
        A list where every node appears after all its dependencies.

    Raises:
        ValueError: If the graph contains a cycle.
    """
    # Build adjacency list (dependency -> dependent) and in-degree map
    in_degree = {}
    adjacency = {}

    # Initialize all nodes
    for node in graph:
        if node not in in_degree:
            in_degree[node] = 0
            adjacency[node] = []

    for node, deps in graph.items():
        for dep in deps:
            if dep not in in_degree:
                in_degree[dep] = 0
                adjacency[dep] = []
            adjacency[dep].append(node)
            in_degree[node] += 1

    # Start with nodes that have no dependencies (in-degree 0)
    queue = [node for node in in_degree if in_degree[node] == 0]
    result = []

    while queue:
        node = queue.pop(0)
        result.append(node)
        for neighbor in adjacency[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(in_degree):
        raise ValueError("Graph contains a cycle")

    return result


o=topo_sort({'a':['b','c'],'b':['c'],'c':[]})
assert o.index('c')<o.index('b')<o.index('a')
try:
    topo_sort({'x':['y'],'y':['x']}); raise SystemExit(1)
except ValueError: pass
print('OK')
