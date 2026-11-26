from __future__ import annotations

import logging

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from app.core.services import AppServices

logger = logging.getLogger(__name__)


def feedback_keyboard(query_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="👍", callback_data=f"fb:{query_id}:1"),
        InlineKeyboardButton(text="👎", callback_data=f"fb:{query_id}:-1"),
    ]])


def create_dispatcher(services: AppServices) -> Dispatcher:
    dispatcher = Dispatcher()

    @dispatcher.message(CommandStart())
    async def start(message: Message) -> None:
        await message.answer("Задайте вопрос по внутренним документам компании. Ответы содержат ссылки на источники.")

    @dispatcher.message(F.text)
    async def question(message: Message) -> None:
        if not message.from_user or not message.text:
            return
        user_id = str(message.from_user.id)
        allowed = await services.repository.check_rate_limit(
            user_id, services.settings.rate_limit_requests, services.settings.rate_limit_window_seconds
        )
        if not allowed:
            await message.answer("Слишком много запросов. Попробуйте через минуту.")
            return
        wait = await message.answer("Ищу ответ по базе знаний…")
        assert services.rag is not None
        response = await services.rag.ask(
            user_id=user_id,
            session_id=f"telegram:{user_id}",
            question=message.text,
            roles=["employee"],
        )
        # Telegram's 4096-character limit is handled without splitting citation blocks mid-message.
        text = response.answer
        if len(text) > 4000:
            text = text[:3950].rsplit("\n", 1)[0] + "\n\nОтвет сокращён для Telegram."
        await wait.edit_text(text, reply_markup=feedback_keyboard(response.query_id))

    @dispatcher.callback_query(F.data.startswith("fb:"))
    async def feedback(callback: CallbackQuery) -> None:
        if not callback.data or not callback.from_user:
            return
        try:
            _, query_id, raw_value = callback.data.split(":")
            saved = await services.repository.save_feedback(query_id, str(callback.from_user.id), int(raw_value))
        except (ValueError, TypeError):
            saved = False
        await callback.answer("Спасибо за оценку!" if saved else "Не удалось сохранить оценку")
        if saved and isinstance(callback.message, Message):
            await callback.message.edit_reply_markup(reply_markup=None)

    @dispatcher.errors()
    async def error_handler(event) -> None:
        logger.exception("Telegram update failed: %s", event.exception)

    return dispatcher


async def run_telegram_bot(services: AppServices) -> None:
    if not services.settings.telegram_enabled:
        return
    if not services.settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_ENABLED=true requires TELEGRAM_BOT_TOKEN")
    bot = Bot(token=services.settings.telegram_bot_token)
    dispatcher = create_dispatcher(services)
    logger.info("Starting Telegram polling")
    await dispatcher.start_polling(bot, handle_signals=False)
