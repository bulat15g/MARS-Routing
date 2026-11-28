"""Provide positional compatibility for named results. See docs/architecture.md#result-records."""

from collections.abc import Iterator, Sequence
from typing import Any, ClassVar


class PositionalRecord(Sequence[Any]):
    """Expose earlier positional operations on a dataclass result. See docs/architecture.md#result-records."""

    __slots__ = ()
    __match_args__: ClassVar[tuple[str, ...]]

    def __iter__(self) -> Iterator[Any]:
        return (getattr(self, name) for name in self.__match_args__)

    def __len__(self) -> int:
        return len(self.__match_args__)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self)[index]
        return getattr(self, self.__match_args__[index])

    def __eq__(self, other: object) -> bool:
        if type(self) is type(other):
            return tuple(self) == tuple(other)
        if isinstance(other, tuple):
            return tuple(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self))
