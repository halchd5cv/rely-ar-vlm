# Run 40 Cycle 2 Small-Batch Pre-Check (`dev7`, 21q)

- `qw000` vs 96q archive flips: `1`
- Correct: `qw000 = 7/21` -> `qw050 = 6/21` (`-1`)
- `selection_loss_full512_right` recovered: `1 / 9` (`['0iED5BojTMI/780-3']`)
- All gained: `['0iED5BojTMI/780-3']` | All lost (regressions): `['2LDriAWltwM/883-2', '3HEYqZgC4ko/856-1']`
- Mean `select_ms`: `278.15` -> `280.04` (`+1.89 ms`, <=20ms gate: `True`)
- Mean `forward_ms`: `2259.2` -> `2238.4` | Mean `kv_mib`: `110.45` -> `110.45` | Max Peak GPU: `19405.8` -> `19415.1`
