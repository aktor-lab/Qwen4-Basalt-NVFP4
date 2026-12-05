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
    # Collect all nodes (including those that only appear as dependencies)
    all_nodes = set(graph.keys())
    for deps in graph.values():
        all_nodes.update(deps)

    # Build adjacency list: dependency -> list of dependents
    # and in-degree count for each node
    adj = {node: [] for node in all_nodes}
    in_degree = {node: 0 for node in all_nodes}

    for node, deps in graph.items():
        for dep in deps:
            adj[dep].append(node)
            in_degree[node] += 1

    # Ensure nodes not in graph keys still have an entry
    for node in all_nodes:
        if node not in graph:
            if node not in adj:
                adj[node] = []

    # Kahn's algorithm
    queue = [node for node in all_nodes if in_degree[node] == 0]
    queue.sort()  # deterministic ordering
    result = []

    while queue:
        node = queue.pop(0)
        result.append(node)
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
        queue.sort()

    if len(result) != len(all_nodes):
        raise ValueError("Graph contains a cycle")

    return result


o=topo_sort({'a':['b','c'],'b':['c'],'c':[]})
assert o.index('c')<o.index('b')<o.index('a')
try:
    topo_sort({'x':['y'],'y':['x']}); raise SystemExit(1)
except ValueError: pass
print('OK')
