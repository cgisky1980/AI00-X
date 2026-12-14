use super::*;

#[tokio::test]
#[ignore = "requires precompiled b12977 CPU and the EG2 text GGUF"]
async fn local_text_retrieval() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/release");
    let dir = root.join("models/embedding/embeddinggemma-2-031f0d4b");
    let exe = root.join("runtime/llama/b12977-cpu/llama-server.exe");
    let run = |q: &str, doc| encode_input(dir.clone(), exe.clone(), q.to_owned(), None, false, doc);
    let mut docs = Vec::new();
    let start = std::time::Instant::now();
    for text in [
        "出差通常坐高铁",
        "周报先写结论",
        "默认使用中文回复",
        "会议开始前十分钟提醒",
        "截图保存在桌面",
        "咖啡不加糖",
        "我的称呼是小周",
        "导航时避开高速",
    ] {
        docs.push(run(text, true).await.unwrap());
    }
    println!("cold + eight documents {:?}", start.elapsed());
    assert!(!ENCODER.lock().await.as_ref().unwrap().vision);
    let mut hits = 0;
    for (i, text) in [
        "商务旅行选哪种交通工具",
        "每周总结的开头怎么写",
        "和我交流用哪种语言",
        "开会提前多久通知我",
        "屏幕快照存在哪里",
        "喝拿铁喜欢甜的吗",
        "我叫什么名字",
        "开车路线有什么偏好",
        "明天会下雨吗",
        "讲个笑话",
        "吃饭了吗",
        "怎么炒鸡蛋",
    ]
    .iter()
    .enumerate()
    {
        let start = std::time::Instant::now();
        let q = run(text, false).await.unwrap();
        let mut scores: Vec<_> = docs
            .iter()
            .enumerate()
            .map(|(n, d)| (n, d.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>()))
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("{i} {:?} {:?} {:?}", scores[0], scores[1], start.elapsed());
        hits += usize::from(scores[0].0 == i);
    }
    shutdown_encoder();
    assert!(hits >= 6, "only {hits}/8 correct");
}

#[test]
fn paused_save_cannot_commit_after_resume() {
    let epoch = std::sync::Mutex::new(0);
    let db = open(Path::new(":memory:")).unwrap();
    let vector = normalize(vec![1.; DIM]).unwrap();
    let save = || insert(&db, "a", 0, b"digest", "private", &vector);
    *epoch.lock().unwrap() += 1;
    assert!(!commit_if_current(&epoch, 0, save).unwrap());
    assert!(search(&db, "a", Some(&vector), "").unwrap().is_empty());
    assert!(commit_if_current(&epoch, 1, save).unwrap());
}

#[test]
fn topic_and_model_isolation_dedup_and_late_write() {
    let mut db = open(Path::new(":memory:")).unwrap();
    assert!(direct_matches(&db, "a", "missing")
        .unwrap()
        .unwrap()
        .is_empty());
    let vector = normalize(vec![1.; DIM]).unwrap();
    for title in ["old", "new"] {
        assert!(insert(&db, "a", 0, b"digest", title, &vector).unwrap());
    }
    assert_eq!(search(&db, "a", Some(&vector), "").unwrap().len(), 1);
    assert!(search(&db, "b", Some(&vector), "").unwrap().is_empty());
    assert_eq!(search(&db, "a", None, "new").unwrap()[0].title, "new");
    assert_eq!(direct_matches(&db, "a", "new").unwrap().unwrap().len(), 1);
    assert!(direct_matches(&db, "a", "other").unwrap().is_none());
    assert!(direct_matches(&db, "a", "").unwrap().is_none());
    assert!(direct_matches(&db, "b", "").unwrap().unwrap().is_empty());
    db.execute("UPDATE images SET space='other'", []).unwrap();
    assert!(search(&db, "a", Some(&vector), "").unwrap().is_empty());
    assert_eq!(purge(&mut db, "a").unwrap(), 1);
    assert!(!insert(&db, "a", 0, b"old", "stale", &vector).unwrap());
    assert!(search(&db, "a", Some(&vector), "").unwrap().is_empty());
}
fn sample(circle: bool) -> String {
    let picture = image::RgbImage::from_fn(320, 224, |x, y| {
        let dx = x as i32 - 160;
        let dy = y as i32 - 112;
        if circle && dx * dx + dy * dy < 90 * 90 {
            image::Rgb([240u8, 0, 0])
        } else if !circle && x % 80 > 20 && x % 80 < 65 && y > 155 - x / 3 && y < 205 {
            image::Rgb([0, 0, 235])
        } else {
            image::Rgb([255, 255, 255])
        }
    });
    let mut data = std::io::Cursor::new(Vec::new());
    picture
        .write_to(&mut data, image::ImageOutputFormat::Png)
        .unwrap();
    STANDARD.encode(data.into_inner())
}

#[test]
fn rejects_invalid_media_and_vectors() {
    assert!(validate_image(&sample(true)).is_ok());
    assert!(validate_image("bad").is_err());
    for invalid in [vec![0.; DIM], vec![1.; 256], vec![f32::NAN; DIM]] {
        assert!(normalize(invalid).is_err());
    }
}

#[tokio::test]
#[ignore = "requires b12977 CPU and the pinned GGUF pair"]
async fn local_image_retrieval() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/release");
    let dir = root.join("models/embedding/embeddinggemma-2-031f0d4b");
    let exe = root.join("runtime/llama/b12977-cpu/llama-server.exe");
    let run = |q: &str, img| encode(dir.clone(), exe.clone(), q.to_owned(), img);
    let original = sample(false);
    let mut crop = std::io::Cursor::new(Vec::new());
    image::load_from_memory(&STANDARD.decode(&original).unwrap())
        .unwrap()
        .crop_imm(5, 5, 310, 214)
        .write_to(&mut crop, image::ImageOutputFormat::Png)
        .unwrap();
    let start = std::time::Instant::now();
    let chart = run("", Some(original)).await.unwrap();
    let first = start.elapsed();
    let (pid, stamp) = {
        let slot = ENCODER.lock().await;
        let worker = slot.as_ref().unwrap();
        (worker.child.id().unwrap(), worker.last_used)
    };
    let cropped = run("", Some(STANDARD.encode(crop.into_inner())))
        .await
        .unwrap();
    let circle = run("", Some(sample(true))).await.unwrap();
    let query = run("蓝色柱状图", None).await.unwrap();
    println!("cold image={first:?}, four calls={:?}", start.elapsed());
    retire_idle(stamp, Duration::ZERO).await;
    let mut times = vec![];
    for n in 0..20 {
        let timer = std::time::Instant::now();
        run(&format!("第{n}张图中的蓝色柱状图"), None)
            .await
            .unwrap();
        times.push(timer.elapsed());
    }
    times.sort();
    println!("warm text median={:?} p95={:?}", times[9], times[18]);
    let latest = {
        let slot = ENCODER.lock().await;
        let worker = slot.as_ref().unwrap();
        assert_eq!(worker.child.id(), Some(pid));
        worker.last_used
    };
    retire_idle(latest, Duration::from_millis(20)).await;
    assert!(ENCODER.lock().await.is_none());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    println!(
        "chart={} circle={}",
        dot(&query, &chart),
        dot(&query, &circle)
    );
    assert!(dot(&query, &chart) > dot(&query, &circle));
    let db = open(Path::new(":memory:")).unwrap();
    insert(&db, "topic", 0, b"chart", "A", &chart).unwrap();
    insert(&db, "topic", 0, b"circle", "B", &circle).unwrap();
    for q in [&query, &cropped] {
        let hits = search(&db, "topic", Some(q), "").unwrap();
        println!(
            "top={} score={} next={}",
            hits[0].title, hits[0].score, hits[1].score
        );
        assert_eq!(hits[0].title, "A");
    }
}
