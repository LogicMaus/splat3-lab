# Splatoon 3 Weapon Range & Damage Chart

A single web page showing every Splatoon 3 multiplayer weapon's range, damage by distance, hits to splat, and who splats first when two weapons face off. Everything is computed from the game's own parameter files. The modelling assumptions are listed at the bottom of the page.

## Sources

- **Weapon parameters, names, kits and icons:** [Leanny/splat3](https://github.com/Leanny/splat3), newest version in its `versions.json`.
- **Projectile physics:** the community "Calculating weapon range" spreadsheet by @xarrotd, @CCOPEDIA and leanyoshi.
- **Brella fire rate and brush swing rate:** [Inkipedia](https://splatoonwiki.org) frame data (CC BY-SA 4.0). These aren't in the parameter files.

## Update to a new game version

Requires Python 3 with `numpy` and `pillow`.

```sh
./scripts/update.sh
```

This downloads the newest version from Leanny/splat3 and rebuilds `index.html`, the only file the site needs. If a version adds something the code doesn't model yet, such as a new weapon class, the script stops and says what's missing. `site/template.html` is the page source.

## License

The page design and source code are by LogicMaus and contributors, released under the MIT license. The game data, weapon names and icons are Nintendo's and are not covered by that license, and neither is the `treat/` folder: the LogicMaus character and Treat Maus button are all rights reserved. Inkipedia frame data is CC BY-SA 4.0, and the range physics follow the community spreadsheet credited above.

Splatoon is a trademark & © of Nintendo. This site is not affiliated with Nintendo.
