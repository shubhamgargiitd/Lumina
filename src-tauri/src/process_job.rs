use std::io;
use std::mem::size_of;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

pub fn attach(pid: u32) -> io::Result<OwnedHandle> {
    // The shell holds the sole job handle. Windows closes it even on a shell crash.
    unsafe {
        let handle = CreateJobObjectW(null(), null());
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(handle);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        let raw = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
        if raw == null_mut() {
            return Err(io::Error::last_os_error());
        }
        let process = OwnedHandle::from_raw_handle(raw);
        if AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Threading::{WaitForSingleObject, PROCESS_SYNCHRONIZE};

    #[test]
    fn dropping_job_reaps_launcher_and_descendant() {
        let mut helper = Command::new(std::env::current_exe().unwrap());
        helper.args([
            "--exact",
            "process_job::tests::dropping_job_reaps_launcher_and_descendant",
            "--nocapture",
        ]);
        match std::env::var("LUMINA_JOB_TEST_ROLE").as_deref() {
            Ok("descendant") => {
                std::thread::sleep(Duration::from_secs(20));
                return;
            }
            Ok("launcher") => {
                std::io::stdin().read_line(&mut String::new()).unwrap();
                let mut child = helper
                    .env("LUMINA_JOB_TEST_ROLE", "descendant")
                    .stdout(Stdio::null())
                    .spawn()
                    .unwrap();
                println!("DESCENDANT_PID={}", child.id());
                std::io::stdout().flush().unwrap();
                child.wait().unwrap();
                return;
            }
            _ => {}
        }

        let mut launcher = helper
            .env("LUMINA_JOB_TEST_ROLE", "launcher")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let job = attach(launcher.id()).unwrap();
        writeln!(launcher.stdin.take().unwrap(), "start").unwrap();
        let stdout = launcher.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some((_, pid)) = line.split_once("DESCENDANT_PID=") {
                    let _ = tx.send(pid.trim().parse::<u32>().unwrap());
                    break;
                }
            }
        });
        let pid = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        unsafe {
            let raw = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
            assert!(!raw.is_null());
            let child = OwnedHandle::from_raw_handle(raw);
            assert_eq!(WaitForSingleObject(child.as_raw_handle(), 0), 258);
            assert!(launcher.try_wait().unwrap().is_none());
            drop(job);
            assert_eq!(WaitForSingleObject(child.as_raw_handle(), 5000), 0);
        }
        assert_eq!(
            unsafe { WaitForSingleObject(launcher.as_raw_handle(), 5000) },
            0
        );
        launcher.wait().unwrap();
    }
}
