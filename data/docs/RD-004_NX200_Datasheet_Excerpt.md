---
doc_id: RD-004
title: NX-200 Datasheet Excerpt (English, Confidential)
dept: 研發
access: rd
products: NX-200
---
> Fictional sample document of "Beichen Microelectronics" for demonstration only.

## Features
- USB 2.0 Full-Speed device with four independent UART channels.
- Baud rate up to 6 Mbps per channel; 256-byte TX and RX FIFO per channel.
- Automatic RS-485 direction control with programmable turnaround delay.
- Integrated 48 MHz oscillator; no external crystal required.

## Absolute Maximum Ratings
| Parameter | Min | Max | Unit |
|---|---|---|---|
| Core supply voltage (VDD18) | -0.3 | 2.2 | V |
| I/O supply voltage (VDD33) | -0.3 | 3.9 | V |
| Storage temperature | -55 | 150 | °C |
| ESD (HBM) | | 2000 | V |

## Power-up Sequence
VDD33 must ramp up before or together with VDD18. The device asserts READY (status register 0x08, bit0) about 5 ms after reset is released; host firmware should not transmit before READY is set.
