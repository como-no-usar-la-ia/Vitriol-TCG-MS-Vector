"""Tests para init_db — reintentos con backoff cuando postgres tarda."""

import asyncio

import pytest

import vector_service.database as database_module
from vector_service.database import init_db


class _ConexionFalsa:
    """Context manager de conexión que falla al entrar si tiene error."""

    def __init__(self, error: Exception | None):
        self._error = error

    async def __aenter__(self):
        if self._error is not None:
            raise self._error
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query):
        return None


class MotorInestable:
    """Engine falso que falla las primeras N conexiones y luego responde."""

    def __init__(self, fallos_iniciales: int):
        self._fallos_restantes = fallos_iniciales
        self.intentos = 0

    def begin(self):
        self.intentos += 1
        if self._fallos_restantes > 0:
            self._fallos_restantes -= 1
            return _ConexionFalsa(OSError("conexión rechazada"))
        return _ConexionFalsa(None)


async def test_init_db_conecta_primer_intento_cuando_db_disponible(monkeypatch):
    motor = MotorInestable(fallos_iniciales=0)
    monkeypatch.setattr(database_module, "engine", motor)

    await init_db()

    assert motor.intentos == 1


async def test_init_db_reintenta_y_recupera_tras_fallos_transitorios(monkeypatch):
    motor = MotorInestable(fallos_iniciales=2)
    monkeypatch.setattr(database_module, "engine", motor)

    await init_db(max_attempts=5, delay_seconds=0)

    assert motor.intentos == 3


async def test_init_db_agota_intentos_y_propaga_error(monkeypatch):
    motor = MotorInestable(fallos_iniciales=10)
    monkeypatch.setattr(database_module, "engine", motor)

    with pytest.raises(OSError):
        await init_db(max_attempts=3, delay_seconds=0)

    assert motor.intentos == 3


async def test_init_db_backoff_crece_exponencial(monkeypatch):
    esperas: list[float] = []

    async def sleep_falso(segundos: float):
        esperas.append(segundos)

    motor = MotorInestable(fallos_iniciales=4)
    monkeypatch.setattr(database_module, "engine", motor)
    monkeypatch.setattr(asyncio, "sleep", sleep_falso)

    await init_db(max_attempts=5, delay_seconds=1.0)

    assert esperas == [1.0, 2.0, 4.0, 8.0]
    assert motor.intentos == 5


async def test_init_db_backoff_con_tope_maximo(monkeypatch):
    esperas: list[float] = []

    async def sleep_falso(segundos: float):
        esperas.append(segundos)

    motor = MotorInestable(fallos_iniciales=3)
    monkeypatch.setattr(database_module, "engine", motor)
    monkeypatch.setattr(asyncio, "sleep", sleep_falso)

    await init_db(max_attempts=4, delay_seconds=20.0)

    # 20, 40→30 (tope), 80→30 (tope)
    assert esperas == [20.0, 30.0, 30.0]
    assert motor.intentos == 4
