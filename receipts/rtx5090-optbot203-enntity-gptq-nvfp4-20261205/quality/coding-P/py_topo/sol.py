def topo_sort(graph):
    """
    Topologically sort a dependency graph.

    Args:
        graph: dict mapping node -> list of nodes it depends on.
               e.g. {"c": ["a", "b"], "a": [], "b": ["a"]}

    Returns:
        List of nodes such that every node appears after all its dependencies.

    Raises:
        ValueError: If the graph contains a cycle.
    """
    # Collect all nodes (including those only appearing as dependencies)
    nodes = set(graph.keys())
    for deps in graph.values():
        nodes.update(deps)

    # Build adjacency: dependency -> list of dependents
    dependents = {node: [] for node in nodes}
    in_degree = {node: 0 for node in nodes}

    for node, deps in graph.items():
        for dep in deps:
            dependents[dep].append(node)
            in_degree[node] += 1

    # Kahn's algorithm
    queue = [node for node in nodes if in_degree[node] == 0]
    result = []

    while queue:
        node = queue.pop(0)
        result.append(node)
        for dependent in dependents[node]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if len(result) != len(nodes):
        raise ValueError("Graph contains a cycle")

    return result


o=topo_sort({'a':['b','c'],'b':['c'],'c':[]})
assert o.index('c')<o.index('b')<o.index('a')
try:
    topo_sort({'x':['y'],'y':['x']}); raise SystemExit(1)
except ValueError: pass
print('OK')
