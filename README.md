# ccminer for KristaTech (`KRISTA` v2.3.1.0, Protocol `71009`)

CUDA GPU miner for **KristaTech (`KRISTA`)** supporting cooperative `-a adam` multi-algorithm solving and KTIP-0016 (`v2.3.1.0`):

- **ADAM Auto-Register:** Automatically registers and renews `0 KRISTA` Free Entry seats (`registerminer pow`) against local/pool `kristatechd` RPCs (port `27979` Mainnet, `27919` Testnet) with `UPGRADE_MODELD` at Block `200` on all chains.
- **Classic PoW & SegWit:** Aligns epoch Dev Treasury payouts (`240`/`20`/`10` blocks) and `default_witness_commitment` BIP 144 coinbase serialization.

### Quick Start (Linux CUDA / Windows)

```bash
./autogen.sh && ./configure --with-cuda=/usr/local/cuda
make -j$(nproc)
./ccminer -a adam -o http://127.0.0.1:27979 -u <rpcuser> -p <rpcpassword> --coinbase-addr=<KT_ADDRESS>
```

---

# ccminer

Based on Christian Buchner's &amp; Christian H.'s CUDA project, no more active on github since 2014.

Check the [README.txt](README.txt) for the additions

BTC donation address: 1AJdfCpLWPNoAMDfHF1wD5y8VgKSSTHxPo (tpruvot)

A part of the recent algos were originally written by [djm34](https://github.com/djm34) and [alexis78](https://github.com/alexis78)

This variant was tested and built on Linux (ubuntu server 14.04, 16.04, Fedora 22 to 25)
It is also built for Windows 7 to 10 with VStudio 2013, to stay compatible with Windows 7 and Vista.

Note that the x86 releases are generally faster than x64 ones on Windows, but that tend to change with the recent drivers.

The recommended CUDA Toolkit version was the [6.5.19](http://developer.download.nvidia.com/compute/cuda/6_5/rel/installers/cuda_6.5.19_windows_general_64.exe), but some light algos could be faster with the version 7.5 and 8.0 (like lbry, decred and skein).

About source code dependencies
------------------------------

This project requires some libraries to be built :

- OpenSSL (prebuilt for win)
- Curl (prebuilt for win)
- pthreads (prebuilt for win)

The tree now contains recent prebuilt openssl and curl .lib for both x86 and x64 platforms (windows).

To rebuild them, you need to clone this repository and its submodules :
    git clone https://github.com/peters/curl-for-windows.git compat/curl-for-windows


Compile on Linux
----------------

Please see [INSTALL](https://github.com/tpruvot/ccminer/blob/linux/INSTALL) file or [project Wiki](https://github.com/tpruvot/ccminer/wiki/Compatibility)
