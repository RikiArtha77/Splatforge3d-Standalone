; Nilai yang wajib sama antara installer penuh dan installer update.
; AppId tidak boleh diubah: dari sinilah Windows mengenali bahwa update
; adalah aplikasi yang sama dengan yang sudah terpasang.

#ifndef AppVersion
  #error Jalankan lewat build.py, atau tambahkan /DAppVersion=x.y.z pada ISCC.
#endif

#define AppName "SplatForge3D"
#define AppExe "SplatForge3D.exe"
#define AppIdValue "{{6F3C2B8E-4D1A-4E7B-9C55-3A9E2F1D7B40}"
; Harus sama dengan APP_MUTEX di core/config.py
#define AppMutexName "SplatForge3DRunning"
