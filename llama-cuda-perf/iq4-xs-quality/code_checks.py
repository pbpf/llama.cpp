#!/usr/bin/env python3
"""Evaluate the two generated Python functions with restricted imports and builtins."""
import argparse
import ast
import json
from pathlib import Path
import re
import signal
import collections
from collections import deque

ALLOWED_CALLS = {'sorted', 'list', 'tuple', 'dict', 'set', 'min', 'max', 'len', 'range', 'enumerate', 'deque', 'int', 'bool'}
ALLOWED_METHODS = {'append', 'appendleft', 'extend', 'pop', 'popleft', 'add', 'get', 'sort', 'copy', 'deque'}


def source_from_answer(answer):
    match = re.fullmatch(r'```(?:python)?\s*\n(.*)\n```', answer, re.DOTALL)
    return match.group(1).strip() if match else answer


def load_function(answer, name):
    tree = ast.parse(source_from_answer(answer))
    body = [node for node in tree.body if not isinstance(node, (ast.ImportFrom, ast.Import))]
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].name != name:
        raise ValueError('Expected exactly the requested function')
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module != 'collections' or any(x.name != 'deque' for x in node.names):
                raise ValueError('Unexpected import')
        elif isinstance(node, ast.Import):
            if any(x.name!='collections' for x in node.names): raise ValueError('Unexpected import')
        elif isinstance(node, ast.Attribute) and node.attr not in ALLOWED_METHODS:
            raise ValueError(f'Unexpected attribute {node.attr}')
        elif isinstance(node, ast.Name) and node.id.startswith('__'):
            raise ValueError(f'Unexpected name {node.id}')
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in ALLOWED_CALLS:
                raise ValueError(f'Unexpected call {node.func.id}')
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError('Unexpected call form')
    safe_builtins = {
        'sorted': sorted, 'list': list, 'tuple': tuple, 'dict': dict, 'set': set,
        'min': min, 'max': max, 'len': len, 'range': range, 'enumerate': enumerate,
        'int': int, 'bool': bool,
    }
    def restricted_import(module, globals=None, locals=None, fromlist=(), level=0):
        if module != 'collections' or level or any(t!='deque' for t in (fromlist or ())):
            raise ImportError(module)
        return collections
    safe_builtins['__import__']=restricted_import
    environment = {'__builtins__': safe_builtins}
    exec(compile(tree, '<model-answer>', 'exec'), environment)
    return environment[name]


def intervals(answer):
    fn = load_function(answer, 'merge_half_open')
    cases = [
        ([], []), ([(1, 2)], [(1, 2)]),
        ([(5, 6), (2, 3), (3, 5), (2, 3)], [(2, 3), (3, 5), (5, 6)]),
        ([(8, 11), (1, 4), (2, 6), (6, 7), (6, 8)], [(1, 6), (6, 8), (8, 11)]),
        ([(3, 6), (1, 4), (6, 9), (5, 7)], [(1, 9)]),
        ([(1, 10), (3, 8), (-2, 1)], [(-2, 1), (1, 10)]),
    ]
    for original, expected in cases:
        args = original.copy()
        assert fn(args) == expected, f'Incorrect result for {original}'
        assert args == original, f'Input was modified for {original}'
    return len(cases)


def bfs(answer):
    fn = load_function(answer, 'min_hops')
    graph = {'s': ['a', 'b'], 'a': ['c'], 'b': ['d'], 'c': ['s', 'd'], 'd': ['t']}
    cases = [({}, 'x', 'x', 0), ({}, 'x', 'y', -1), (graph, 's', 't', 3),
             (graph, 's', 'd', 2), (graph, 't', 's', -1), (graph, 'c', 'b', 2),
             ({1: [2], 2: [1]}, 1, 99, -1)]
    for g, source, target, expected in cases:
        assert fn(g, source, target) == expected, f'Wrong hops from {source} to {target}'
    return len(cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    methods = {'interval-code': intervals, 'bfs-code': bfs}
    for line in args.input.read_text().splitlines():
        row = json.loads(line)
        if row['case'] not in methods:
            continue
        try:
            signal.alarm(2)
            print(row['variant'], row['case'], row['temperature'], methods[row['case']](row['content']), 'tests passed')
        except (ValueError, TypeError, SyntaxError, AssertionError, NameError) as error:
            print(row['variant'], row['case'], row['temperature'], 'inspect:', error)
        finally:
            signal.alarm(0)
