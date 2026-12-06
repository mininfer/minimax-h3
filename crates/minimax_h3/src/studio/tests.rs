use super::*;
use serde_json::json;
use std::os::unix::fs::PermissionsExt;
use std::thread;

fn draft() -> Draft {
    Draft {
        prompt: "test image".into(),
        mode: "image".into(),
        width: 256,
        height: 256,
        frames: 1,
        iterations: 1,
        seed: 1,
        media: Vec::new(),
    }
}

fn wait_for<T>(description: &str, mut observe: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(result) = observe() {
            return result;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {description}"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn two_instances_share_generation_ownership() {
    const OWNER_HOME: &str = "MINIMAX_H3_TEST_STUDIO_OWNER_HOME";
    if let Some(home) = std::env::var_os(OWNER_HOME) {
        let home = PathBuf::from(home);
        let store = WorkerStore::open(home.clone(), home.join("engine")).unwrap();
        store.start(draft()).unwrap();
        // The parent holds this pipe open while it starts the competing instance.
        std::io::stdin().read_line(&mut String::new()).unwrap();
        return;
    }

    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let root = home.join(".local/share/minimax-h3-studio");
    let engine = home.join("engine");
    fs::create_dir_all(&root).unwrap();
    fs::write(
        &engine,
        r#"#!/bin/sh
set -eu
test "$1" = generate && test -f "$2"
echo "$PWD" >> ../../launches
while test -f "$2" && ! test -f ../../finish; do sleep 0.05; done
"#,
    )
    .unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
    let path = engine.to_str().unwrap();
    let models = json!({ "fl2va": "", "ref2va": "", "image_dit": path,
        "text_encoder": path, "tokenizer": path, "video_vae": "", "image_vae": path,
        "audio_vae": "" });
    save_atomic(&root.join("models.json"), &models).unwrap();

    let mut owner = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "studio::tests::two_instances_share_generation_ownership",
        ])
        .env(OWNER_HOME, home)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let launches = root.join("launches");
    let first_job = wait_for("the first engine to start", || {
        let log = fs::read_to_string(&launches).ok()?;
        Some(Path::new(log.lines().next()?).join("job.json"))
    });
    let status = || {
        serde_json::from_slice::<Job>(&fs::read(&first_job).unwrap())
            .unwrap()
            .status
    };
    assert_eq!(status(), "running");

    let open = || WorkerStore::open(home.to_owned(), engine.clone());
    match open() {
        Ok(second) => {
            second.start(draft()).unwrap();
            wait_for("the second engine to start", || {
                (fs::read_to_string(&launches).unwrap().lines().count() == 2).then_some(())
            });
        }
        Err(error) => assert!(error.to_string().contains("already in use"), "{error}"),
    }
    let observation = (
        status(),
        fs::read_to_string(&launches).unwrap().lines().count(),
    );
    owner.kill().unwrap();
    owner.wait().unwrap();
    assert_eq!(
        observation,
        ("running".into(), 1),
        "(first job status, engine launches)"
    );

    let error = open().err().expect("the orphaned engine is still running");
    assert!(error.to_string().contains("already in use"), "{error}");
    assert_eq!(status(), "running");
    fs::write(root.join("finish"), "").unwrap();
    let _reopened = wait_for("Studio to reopen after the engine exits", || open().ok());
    assert_eq!(status(), "interrupted");
}

#[test]
fn imported_reference_media_round_trip_through_history_and_reuse() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().canonicalize().unwrap();
    let run = home.join("reference-run");
    fs::create_dir(&run).unwrap();
    for file in [
        "output.mp4",
        "preview.png",
        "clip.mp4",
        "track.wav",
        "picture.png",
    ] {
        fs::write(run.join(file), []).unwrap();
    }
    let conditions = json!([
        {"kind":"image", "path":"picture.png", "width":320, "height":192},
        {"kind":"audio", "path":run.join("track.wav")},
        {"kind":"video", "path":"clip.mp4", "width":192, "height":128, "soundtrack":"clip.mp4"},
        {"kind":"video", "path":"clip.mp4", "width":128, "height":192, "soundtrack":"track.wav"},
        {"kind":"video", "path":"clip.mp4", "width":256, "height":256, "soundtrack":null}
    ]);
    save_atomic(
        &run.join("request.json"),
        &json!({
            "dit":"model", "seed":13, "prompt":"reference", "family":"ref2va",
            "steps":10, "frames":73, "width":512, "height":288, "conditions":conditions
        }),
    )
    .unwrap();
    let open = || WorkerStore::open(home.clone(), home.join("engine")).unwrap();
    let store = open();
    let id = store.import_dir(&run).unwrap();
    let job_file = store.root.join("jobs").join(id).join("job.json");
    let mut job: Job = serde_json::from_slice(&fs::read(&job_file).unwrap()).unwrap();
    assert_eq!(job.draft.mode, "reference");
    assert_eq!(job.draft.media.len(), 5);
    assert!(job.draft.media[2].use_soundtrack);
    assert_eq!(job.draft.media[2].soundtrack, None);
    assert!(!job.draft.media[4].use_soundtrack);

    // History written before media were imported must also be reusable.
    job.draft.media.clear();
    save_atomic(&job_file, &job).unwrap();
    drop(store);
    let reopened = open();
    let draft = reopened.inner.lock().unwrap().jobs[0].draft.clone();
    let checkpoint = run.join("preview.png").display().to_string();
    let models = Models {
        ref2va: checkpoint.clone(),
        text_encoder: checkpoint.clone(),
        tokenizer: checkpoint.clone(),
        video_vae: checkpoint.clone(),
        audio_vae: checkpoint,
        ..Models::default()
    };
    let request = reopened
        .build_request(&draft, &models, &home.join("next"))
        .unwrap();
    let mut expected = conditions;
    for item in expected.as_array_mut().unwrap() {
        for field in ["path", "soundtrack"] {
            if let Some(value) = item[field].as_str() {
                item[field] = json!(run.join(value));
            }
        }
    }
    assert_eq!(serde_json::to_value(request.conditions).unwrap(), expected);
}
