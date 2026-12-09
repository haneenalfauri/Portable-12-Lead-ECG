# Firmware: wireless multi-board ECG protocol

Firmware for TI CC1350 LaunchPad boards (SimpleLink SDK, TI-RTOS), written on top of the TI proprietary-RF examples, whose BSD license notices are kept in each file.

| File | Runs on | Role |
|---|---|---|
| `controller.c` | central controller | Sends a permit packet with one board's ID, waits for that board's ECG packet, then moves to the next board (round robin) |
| `sensor_board.c` | each ECG board | Stays in receive mode, buffers ECG samples, and transmits only when it receives a permit with its own ID |
| `rf_settings.c` | both | Shared radio configuration (generated with SmartRF Studio) so controller and boards are compatible |

## Protocol details

- **Address filtering:** each board answers only permits carrying its own ID, so only one board transmits at a time and packets do not collide.
- **Advanced packet mode:** the controller accepts payloads of up to 2,006 bytes, enough for a block of ECG samples plus the board ID.
- **Receive timeout:** if a board does not answer within 30 ms, the controller moves on to the next one, so one failed board does not stall the others.
- **Power saving:** after 50 consecutive failed polls the controller enters a low-power sleep mode. Boards can time out of receive mode after a long period of inactivity.

## Building

Import the files into a TI proprietary-RF example project (for example `rfPacketRx` / `rfPacketTx`) in Code Composer Studio for the CC1350 LaunchPad, then replace the example's source files with these.
