## O que muda

<!-- Uma ou duas frases. -->

## Por quê

<!-- Se corrige um bug: qual era a causa raiz, não só o sintoma. -->

## Como verificar

```bash
pytest tests/ -v
```

<!-- Comandos ou passos para reproduzir o comportamento novo. -->

---

## Checklist

- [ ] `pytest tests/` passa
- [ ] `ruff check src tests` passa
- [ ] Comportamento novo tem teste; bug corrigido tem teste de **regressão**
      (que falharia antes desta mudança)
- [ ] Constantes novas vieram de medição, não de estimativa — e o comentário
      diz de onde
- [ ] Dependência nova é **opcional** e está registrada em `system/deps.py`
      com o que habilita, o plano B, como instalar e a **licença**
- [ ] Nenhuma API paga, nenhum serviço de nuvem obrigatório
- [ ] Se mudou uma decisão documentada em `docs/SCIENTIFIC_BASIS.md`, o
      documento foi atualizado
- [ ] Se adicionou dependência com licença diferente, `NOTICE.md` foi atualizado
