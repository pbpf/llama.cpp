from switch import *
with (home/'.local/state/llama.cpp/install.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_files()
    check(ini.read_bytes()==preset(old),'unexpected current model preset')
    check((backup/'model.ini.installed').read_bytes()==(here/'model.ini.installed').read_bytes(),'preset mismatch')
    check(system('is-active',unit)=='active','router state')
    check(drop.exists(),'missing rank override')
    check(all((root/'bin'/entry).resolve()==new/'bin'/entry for entry in names),'release')
    idle()
    system('stop',unit)
    try:
        apply_preset(new)
        health(new)
    except BaseException:
        system('stop',unit)
        apply_preset(old)
        system('start',unit)
        raise
