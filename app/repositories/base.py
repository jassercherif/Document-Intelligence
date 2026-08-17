from sqlalchemy.ext.asyncio import AsyncSession


class BaseRepository:
    """Thin abstraction over an AsyncSession for a single aggregate.

    Repositories isolate persistence concerns (queries, commits) from
    business logic, so services and routes never touch SQL directly and
    can be unit-tested against a mocked session.
    """

    def __init__(self, db: AsyncSession):
        self.db = db
