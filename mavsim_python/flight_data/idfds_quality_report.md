# IDF_DS SpeedyBee subset: data-quality report

110 laps with telemetry. Laps 1-120 are listed in the dataset readme; not in this archive: [68, 112, 113, 114, 115, 116, 117, 118, 119, 120].
109 of 110 laps pass every convention check (axes, units, frames, timing) and import repeatably.
80 of 110 laps have a usable INAV wind estimate (needed for the derived airspeed).
Flags do not stop a lap from being used; they say what to be careful with.


| lap | duration (s) | GPS | checks | fingerprint | notes |
|---|---|---|---|---|---|
| 1 | 444 | 2323 | conventions verified | `a0f8a8681627` |  |
| 2 | 448 | 2352 | conventions verified | `f57a6995b5a3` |  |
| 3 | 477 | 2482 | conventions verified | `69c98adae95c` |  |
| 4 | 451 | 2370 | conventions verified | `c883bfd43e8b` |  |
| 5 | 478 | 2513 | conventions verified | `4d91d0256eeb` |  |
| 6 | 510 | 2659 | conventions verified | `39453679b4c1` |  |
| 7 | 525 | 2756 | conventions verified | `9c73a61c6dc7` |  |
| 8 | 537 | 2822 | conventions verified | `17385417d07b` |  |
| 9 | 510 | 2680 | conventions verified | `532fc500c032` |  |
| 10 | 505 | 2654 | conventions verified | `c2f87a8120c9` |  |
| 11 | 473 | 2484 | conventions verified | `c6b608bf1c24` |  |
| 12 | 492 | 2584 | conventions verified | `e24d34746c8f` |  |
| 13 | 494 | 2596 | conventions verified | `1c9888f8bebf` |  |
| 14 | 499 | 2621 | conventions verified | `ff20a6af430a` |  |
| 15 | 481 | 2525 | conventions verified | `a90ed22050c2` |  |
| 16 | 458 | 2402 | conventions verified | `973d60691be5` |  |
| 17 | 470 | 2467 | conventions verified | `44a4bdbdf8df` |  |
| 18 | 459 | 2412 | conventions verified | `31f8d5a5cb94` |  |
| 19 | 473 | 2488 | conventions verified | `5b4bbc076618` |  |
| 20 | 524 | 2751 | conventions verified | `1e3ccc49b9db` |  |
| 21 | 463 | 2432 | conventions verified | `37bedf948154` |  |
| 22 | 446 | 2330 | conventions verified | `b7f066db2b20` |  |
| 23 | 404 | 2124 | conventions verified | `83dc8ebd2979` | airspeed heading dependence with wind removed (m/s): ground speed 2.01 m/s; the wind estimate is usable when removing it reduces this |
| 24 | 435 | 2288 | conventions verified | `35e88c79c445` | airspeed heading dependence with wind removed (m/s): ground speed 0.62 m/s; the wind estimate is usable when removing it reduces this |
| 25 | 468 | 2458 | conventions verified | `d68b3416a26e` |  |
| 26 | 463 | 2430 | conventions verified | `6575d2547fc0` |  |
| 27 | 501 | 2615 | conventions verified | `0dbcf0c80fb8` |  |
| 28 | 480 | 2505 | conventions verified | `92fad9d4297f` |  |
| 29 | 490 | 2576 | conventions verified | `e547d2ec2705` |  |
| 30 | 535 | 2811 | conventions verified | `6c303b78af0e` |  |
| 31 | 516 | 2687 | conventions verified | `a89c70248a02` |  |
| 32 | 518 | 2718 | conventions verified | `22dd19c40ca7` |  |
| 33 | 503 | 0 | conventions verified | `285ffd2b1015` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 34 | 513 | 0 | conventions verified | `c0bfa58ec13c` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 35 | 505 | 0 | conventions verified | `95e15f7c3c47` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 36 | 515 | 0 | conventions verified | `b404d63c3b63` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 37 | 506 | 0 | conventions verified | `ba2817a4359e` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 38 | 544 | 0 | conventions verified | `c9adfed523ec` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 39 | 502 | 0 | conventions verified | `20684640a55c` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 40 | 522 | 0 | conventions verified | `7a3db1d2b6ce` | channels not in this lap: ['wind[0]', 'wind[1]', 'activeWpNumber']; GPS file has no fixes; wind estimate: not logged in this lap |
| 41 | 424 | 2219 | conventions verified | `dc0e371d3671` |  |
| 42 | 443 | 2328 | conventions verified | `fcd7527730b8` | airspeed heading dependence with wind removed (m/s): ground speed 0.41 m/s; the wind estimate is usable when removing it reduces this |
| 43 | 434 | 2277 | conventions verified | `e1a149c898b4` | airspeed heading dependence with wind removed (m/s): ground speed 1.62 m/s; the wind estimate is usable when removing it reduces this |
| 44 | 460 | 2419 | conventions verified | `15d3bf83ce2a` | airspeed heading dependence with wind removed (m/s): ground speed 0.83 m/s; the wind estimate is usable when removing it reduces this |
| 45 | 479 | 2515 | conventions verified | `22cdc958a9b1` | airspeed heading dependence with wind removed (m/s): ground speed 0.86 m/s; the wind estimate is usable when removing it reduces this |
| 46 | 471 | 2475 | conventions verified | `14a89875d972` | airspeed heading dependence with wind removed (m/s): ground speed 0.96 m/s; the wind estimate is usable when removing it reduces this |
| 47 | 494 | 2592 | conventions verified | `b6a3a1b89de3` |  |
| 48 | 430 | 2241 | conventions verified | `5ed705356e4b` |  |
| 49 | 443 | 2326 | conventions verified | `2f6ee20591fd` | airspeed heading dependence with wind removed (m/s): ground speed 2.35 m/s; the wind estimate is usable when removing it reduces this |
| 50 | 459 | 2413 | conventions verified | `dce8a4601e92` |  |
| 51 | 453 | 2379 | conventions verified | `59e28d0d5399` |  |
| 52 | 469 | 2465 | conventions verified | `232de32c000d` |  |
| 53 | 425 | 1133 | conventions verified | `8c7f9d21c0d7` | 31 GPS gaps, longest 16.7 s; wind estimate: INAV logged no wind estimate (all zero) |
| 54 | 439 | 1142 | conventions verified | `370d09609b67` | 31 GPS gaps, longest 16.8 s; wind estimate: INAV logged no wind estimate (all zero) |
| 55 | 437 | 1023 | conventions verified | `02f168253e47` | 26 GPS gaps, longest 25.0 s; wind estimate: INAV logged no wind estimate (all zero) |
| 56 | 448 | 1217 | conventions verified | `404af80e3b99` | 28 GPS gaps, longest 25.0 s; wind estimate: INAV logged no wind estimate (all zero) |
| 57 | 458 | 1116 | conventions verified | `82843bf64eb6` | 26 GPS gaps, longest 37.5 s |
| 58 | 431 | 2267 | conventions verified | `0e6f3f1dcc1c` |  |
| 59 | 440 | 2310 | conventions verified | `169e3de71df2` |  |
| 60 | 449 | 2357 | conventions verified | `68f439c3d86e` |  |
| 61 | 451 | 2368 | conventions verified | `c156d58d9fc2` |  |
| 62 | 433 | 2275 | conventions verified | `f29d69b31d4a` |  |
| 63 | 427 | 2229 | conventions verified | `3083fa4c9af2` |  |
| 64 | 442 | 2321 | conventions verified | `8c4e96e7f5f0` |  |
| 65 | 457 | 2400 | conventions verified | `997d337cbda9` |  |
| 66 | 476 | 2498 | conventions verified | `39cecef3c44f` |  |
| 67 | 456 | 2393 | conventions verified | `48dfc3cb1e8d` | airspeed heading dependence with wind removed (m/s): ground speed 1.54 m/s; the wind estimate is usable when removing it reduces this |
| 69 | 454 | 2388 | FAIL: north change vs integrated velocity over 2 s, RMS (m), east change vs integrated velocity over 2 s, RMS (m) | `9b20b4bfcab9` | 3 position jump(s) of up to 75 m, first 21.5 s into the lap |
| 70 | 483 | 2538 | conventions verified | `decd1d21df7e` | airspeed heading dependence with wind removed (m/s): ground speed 0.41 m/s; the wind estimate is usable when removing it reduces this |
| 71 | 472 | 2479 | conventions verified | `b4cee70ef2f1` | airspeed heading dependence with wind removed (m/s): ground speed 1.27 m/s; the wind estimate is usable when removing it reduces this |
| 72 | 445 | 2321 | conventions verified | `80ec14145475` |  |
| 73 | 446 | 2342 | conventions verified | `fc622e09eae5` |  |
| 74 | 456 | 2395 | conventions verified | `35782bcdec00` |  |
| 75 | 468 | 2462 | conventions verified | `b8281fa7ca66` |  |
| 76 | 472 | 2482 | conventions verified | `3fa7a3ffbf30` | airspeed heading dependence with wind removed (m/s): ground speed 1.07 m/s; the wind estimate is usable when removing it reduces this |
| 77 | 452 | 2373 | conventions verified | `4c1f702bded0` | barometer - nav altitude, median (m): barometer drift |
| 78 | 461 | 2423 | conventions verified | `2b0360bd9ef2` | barometer - nav altitude, median (m): barometer drift |
| 79 | 494 | 2594 | conventions verified | `99832719e346` | barometer - nav altitude, median (m): barometer drift |
| 80 | 503 | 2642 | conventions verified | `aca4cbc36f25` | barometer - nav altitude, median (m): barometer drift |
| 81 | 542 | 2843 | conventions verified | `9e4b23751524` | barometer - nav altitude, median (m): barometer drift |
| 82 | 470 | 2462 | conventions verified | `73fd4d884e40` |  |
| 83 | 472 | 2477 | conventions verified | `2edc6310a729` |  |
| 84 | 475 | 2497 | conventions verified | `af1536969a67` |  |
| 85 | 468 | 2462 | conventions verified | `a88b52d026bf` |  |
| 86 | 500 | 2626 | conventions verified | `f8f4c4f040b5` |  |
| 87 | 451 | 2358 | conventions verified | `7388d389b85b` |  |
| 88 | 456 | 2397 | conventions verified | `e47ec5ebb3a4` |  |
| 89 | 465 | 2445 | conventions verified | `cca86e8d0b27` |  |
| 90 | 443 | 2326 | conventions verified | `5814db3a0c96` |  |
| 91 | 469 | 2464 | conventions verified | `517292b2a66a` |  |
| 92 | 411 | 2155 | conventions verified | `677429b4fb77` |  |
| 93 | 393 | 2065 | conventions verified | `29bbfacc3275` | airspeed heading dependence with wind removed (m/s): ground speed 0.64 m/s; the wind estimate is usable when removing it reduces this |
| 94 | 409 | 2149 | conventions verified | `39223f5c1a4c` | airspeed heading dependence with wind removed (m/s): ground speed 0.82 m/s; the wind estimate is usable when removing it reduces this |
| 95 | 427 | 2241 | conventions verified | `e007cae56042` |  |
| 96 | 432 | 2268 | conventions verified | `2150b1a47f2a` |  |
| 97 | 454 | 2368 | conventions verified | `e712123e9328` |  |
| 98 | 421 | 2201 | conventions verified | `905e52024c25` |  |
| 99 | 450 | 2344 | conventions verified | `785c12a19238` |  |
| 100 | 494 | 2597 | conventions verified | `456c76b54ff0` |  |
| 101 | 513 | 2696 | conventions verified | `c6adad69f715` |  |
| 102 | 517 | 2716 | conventions verified | `fa10f6ca5999` |  |
| 103 | 522 | 2744 | conventions verified | `06be797adfbe` |  |
| 104 | 517 | 2719 | conventions verified | `a2aae90544bb` |  |
| 105 | 447 | 2335 | conventions verified | `069aaffe8f6f` |  |
| 106 | 458 | 2406 | conventions verified | `827ef102c172` | airspeed heading dependence with wind removed (m/s): ground speed 0.24 m/s; the wind estimate is usable when removing it reduces this |
| 107 | 450 | 2366 | conventions verified | `de8e3b3390da` | airspeed heading dependence with wind removed (m/s): ground speed 0.35 m/s; the wind estimate is usable when removing it reduces this |
| 108 | 438 | 2303 | conventions verified | `7ced8a803ee1` | airspeed heading dependence with wind removed (m/s): ground speed 1.15 m/s; the wind estimate is usable when removing it reduces this |
| 109 | 478 | 2514 | conventions verified | `f2212659a7fd` | airspeed heading dependence with wind removed (m/s): ground speed 0.83 m/s; the wind estimate is usable when removing it reduces this |
| 110 | 484 | 2543 | conventions verified | `017767727a40` |  |
| 111 | 479 | 2518 | conventions verified | `d2e486051332` |  |
