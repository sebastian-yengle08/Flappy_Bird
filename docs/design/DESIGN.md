# Sistema de diseño · Flappy Bird Q-Learning

Este documento explica las decisiones de diseño de la aplicación. Los valores exactos están en `design-tokens.json` y en las variables CSS de `app.py`. La vista previa es `design-preview.html`.

## Color

- **Tinta y papel** (`--ink`, `--paper`): texto azul muy oscuro sobre gris azulado claro. El contraste supera 4.5:1 en texto normal.
- **Mar** (`--sea`, `--sea-d`): acento único para acciones. En modo oscuro se aclara para mantener el contraste.
- **Estados** (`--err-bg`, `--err-ink`): aviso de error con fondo tenue y texto oscuro, para no depender sólo del color.
- **Escenario** (`--stage-bg`, `--field`): el fondo del juego usa colores propios para que el canvas no cambie con el tema.

## Radios

Tres niveles (`--r-xs`, `--r-sm`, `--r-md`) más `--r-lg` para tarjetas grandes. Cada contenedor anidado usa un radio que suma el espacio interior, para que las esquinas se vean concéntricas.

## Movimiento

- `--dur-fast` (120 ms) para respuestas al toque, `--dur` (220 ms) para la revelación del resultado.
- `--ease` es una curva de salida. El movimiento sólo responde a una acción del usuario: el valor Q, la revelación del resultado y el cambio de semilla.
- Con `prefers-reduced-motion` se desactivan las transiciones y el paralaje del fondo.

## Accesibilidad

- El resultado de cada partida se anuncia en una región `aria-live="polite"`.
- El canvas es enfocable y se puede pausar con toque, clic o la barra espaciadora.
- Los botones tienen al menos 40 px de área táctil.

## Estados

- **Vacío**: el canvas muestra «Cargando partida…» antes de la primera ejecución.
- **Error**: aviso con botón «Reintentar».
- **Terminado**: panel con el motivo (chocó o llegó al límite) y los pasos.

## Mantenimiento

Al cambiar un valor en `app.py`, regenera los tokens con el mismo script de exportación y revisa `design-preview.html`.
