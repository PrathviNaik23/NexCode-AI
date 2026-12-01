"""Repository dependency classification and graph utilities."""

from .analyzer import DependencyAnalysisError, analyze_dependencies, normalize_package_name
from .distribution_aliases import DISTRIBUTION_TO_IMPORT_NAMES
from .graph import DependencyGraph, build_dependency_graph
from .models import (
    CircularDependency,
    DependencyAnalysis,
    DependencyEdge,
    DependencyGraphInfo,
    DependencyInfo,
    DependencyKind,
    DependencyNode,
)
from .resolver import (
    ModuleResolution,
    RepositoryModuleResolver,
    resolve_import,
)

__all__ = [
    "CircularDependency",
    "DependencyAnalysis",
    "DependencyAnalysisError",
    "DependencyEdge",
    "DependencyGraph",
    "DependencyGraphInfo",
    "DependencyInfo",
    "DependencyKind",
    "DependencyNode",
    "DISTRIBUTION_TO_IMPORT_NAMES",
    "ModuleResolution",
    "RepositoryModuleResolver",
    "analyze_dependencies",
    "build_dependency_graph",
    "normalize_package_name",
    "resolve_import",
]
