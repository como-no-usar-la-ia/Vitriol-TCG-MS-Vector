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
