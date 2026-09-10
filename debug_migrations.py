import asyncio
import faulthandler
import sys

sys.path.insert(0, ".")
faulthandler.dump_traceback_later(25, exit=True)

from app.app import create_app

app = create_app()


async def main():
    async with app.router.lifespan_context(app):
        print("LIFESPAN OK", flush=True)


asyncio.run(main())
print("DONE", flush=True)
