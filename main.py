from __future__ import annotations

import asyncio
import logging

from app.bootstrap import build_application
from constants import AI_NAME


async def async_main() -> None:
    logger = logging.getLogger("main")

    app = await build_application()

    # start dos serviços (STT, orchestrator, plugins, etc)
    await app.start()

    logger.info("%s iniciada com sucesso.", AI_NAME)

    try:
        # loop principal da aplicação
        while app.services['state'].running:
            await asyncio.sleep(1)

    finally:
        logger.info("Encerrando aplicação...")
        await app.stop()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    # Evita spam de requisições HTTP HTTP do Ollama/GPT-SoVITS no console.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    # Evita log gigante do gateway do Discord com payload READY/IDENTIFY.
    logging.getLogger("discord.gateway").setLevel(logging.WARNING)
    logging.getLogger("discord.client").setLevel(logging.WARNING)

    try:
        asyncio.run(async_main())

    except KeyboardInterrupt:
        logging.getLogger("main").info("Encerrado pelo usuário.")

    except Exception as e:
        logging.getLogger("main").exception(f"Erro fatal: {e}")


if __name__ == "__main__":
    main()
