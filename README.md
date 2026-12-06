# ⚠️ Archivo educativo — no usar en producción

Este repositorio se publica **tal como quedó**, como parte de la colección
[«Cómo NO usar la IA»](https://github.com/como-no-usar-la-ia): un museo de
anti-patrones sobre lo que ocurre cuando un sistema grande queda en manos de
agentes de IA sin los controles adecuados.

- **No lo uses en producción.** Credenciales, hosts y datos personales fueron
  reemplazados por placeholders, así que lo más probable es que no funcione.
- **Sin soporte ni mantenimiento.** Las ramas y el historial se conservan a propósito.
- Licencia: [AGPL-3.0](LICENSE). Las marcas y los materiales de terceros
  pertenecen a sus dueños.

---

# vector-service

Generación de embeddings e indexación vectorial (pgvector) para la búsqueda semántica del catálogo multi-TCG.

## Referencias

- Documentación: [`docs/VECTOR_INDEXER.md`](../../docs/VECTOR_INDEXER.md) (raíz del proyecto)
- Contrato consumido: `evt.catalog.resolved.v1` (producido por catalog)

## Uso

```bash
vector-service serve                  # API HTTP (puerto 8006, env prefix VECTOR_)
vector-service index-all --game mtg   # indexado batch
vector-service index-card CARD_ID     # indexado de una carta
vector-service consumer               # consumer NATS del tópico de catálogo
vector-service status                 # cobertura de indexado
```

## Desarrollo

```bash
source .venv/bin/activate
pytest tests/ -x -q
ruff check src/ tests/
```
