let mediaRecorder;
let audioChunks = [];

async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = event => {
        audioChunks.push(event.data);
    };

    mediaRecorder.start();
    alert("Recording started...");
}

function stopRecording() {
    mediaRecorder.stop();

    mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
        const formData = new FormData();
        formData.append("audio", audioBlob, "live.wav");

        const response = await fetch("/analyze", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        document.getElementById("text").innerText = result.text;
        document.getElementById("emotion").innerText = result.emotion;
        document.getElementById("confidence").innerText = result.confidence;
    };

    alert("Recording stopped. Analyzing...");
}
