// camera.js — Camera access for mobile devices

let cameraStream = null;

async function openCamera() {
    const container = document.getElementById('cameraContainer');
    const video = document.getElementById('cameraVideo');

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
            audio: false,
        });
        video.srcObject = cameraStream;
        container.style.display = 'block';
        document.getElementById('uploadZone').style.display = 'none';
        document.querySelector('.upload-actions').style.display = 'none';
    } catch (e) {
        showToast('❌ Gagal mengakses kamera: ' + e.message);
    }
}

function capturePhoto() {
    const video = document.getElementById('cameraVideo');
    const canvas = document.getElementById('cameraCanvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(function(blob) {
        const file = new File([blob], 'camera_capture.jpg', { type: 'image/jpeg' });
        window._capturedFile = file;
        const url = URL.createObjectURL(blob);
        showPreview(url);
        closeCamera();
    }, 'image/jpeg', 0.9);
}

function closeCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(t => t.stop());
        cameraStream = null;
    }
    const container = document.getElementById('cameraContainer');
    container.style.display = 'none';
    document.getElementById('uploadZone').style.display = '';
    document.querySelector('.upload-actions').style.display = '';
}
