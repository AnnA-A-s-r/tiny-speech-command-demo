package com.example.miniasrdemo;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final int REQUEST_RECORD_AUDIO = 1001;
    private static final int SAMPLE_RATE = 16000;
    private static final String SERVER_URL = "http://127.0.0.1:8000/predict";

    private final AtomicBoolean isRecording = new AtomicBoolean(false);
    private Button recordButton;
    private Button stopButton;
    private TextView resultText;
    private File recordingFile;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
    }

    private void buildUi() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int padding = dp(20);
        layout.setPadding(padding, padding, padding, padding);

        TextView title = new TextView(this);
        title.setText("Mini ASR Demo");
        title.setTextSize(26);
        title.setPadding(0, 0, 0, dp(16));
        layout.addView(title);

        recordButton = new Button(this);
        recordButton.setText("Record");
        layout.addView(recordButton, matchWidth());

        stopButton = new Button(this);
        stopButton.setText("Stop & Predict");
        stopButton.setEnabled(false);
        layout.addView(stopButton, matchWidth());

        resultText = new TextView(this);
        resultText.setText("Record one keyword: yes, no, up, down, left, right, on, off, stop, go, zero, one, two, three, four, five, six, seven, eight, nine.");
        resultText.setTextSize(16);
        resultText.setPadding(0, dp(16), 0, 0);
        layout.addView(resultText, matchWidth());

        recordButton.setOnClickListener(view -> startRecordingWithPermission());
        stopButton.setOnClickListener(view -> stopRecording());
        setContentView(layout);
    }

    private LinearLayout.LayoutParams matchWidth() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private void startRecordingWithPermission() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQUEST_RECORD_AUDIO);
            return;
        }
        startRecording();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQUEST_RECORD_AUDIO) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startRecording();
            } else {
                showMessage("Microphone permission denied.");
            }
        }
    }

    private void startRecording() {
        if (isRecording.get()) {
            return;
        }

        recordingFile = new File(getCacheDir(), "mini_asr_recording.wav");
        isRecording.set(true);
        recordButton.setEnabled(false);
        stopButton.setEnabled(true);
        showMessage("Recording... speak one keyword, then tap Stop & Predict.");

        Thread recordingThread = new Thread(() -> {
            try {
                recordWavUntilStopped(recordingFile);
                runOnUiThread(() -> showMessage("Recording saved. Sending to Mac server..."));
                sendRecordingToServer(recordingFile);
            } catch (Exception error) {
                runOnUiThread(() -> showMessage("Recording or prediction failed: " + error.getMessage()));
            } finally {
                runOnUiThread(() -> {
                    recordButton.setEnabled(true);
                    stopButton.setEnabled(false);
                });
            }
        });
        recordingThread.start();
    }

    private void stopRecording() {
        if (!isRecording.get()) {
            return;
        }
        isRecording.set(false);
        stopButton.setEnabled(false);
    }

    private void recordWavUntilStopped(File outputFile) throws IOException {
        int minBufferSize = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
        );
        if (minBufferSize <= 0) {
            throw new IOException("Could not create audio buffer.");
        }

        AudioRecord recorder = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                minBufferSize
        );
        short[] buffer = new short[minBufferSize / 2];
        long dataBytes = 0;

        try (FileOutputStream outputStream = new FileOutputStream(outputFile)) {
            writeWavHeader(outputStream, 0);
            recorder.startRecording();

            while (isRecording.get()) {
                int samplesRead = recorder.read(buffer, 0, buffer.length);
                if (samplesRead > 0) {
                    byte[] bytes = shortsToLittleEndianBytes(buffer, samplesRead);
                    outputStream.write(bytes);
                    dataBytes += bytes.length;
                }
            }
        } finally {
            recorder.stop();
            recorder.release();
        }

        rewriteWavHeader(outputFile, dataBytes);
    }

    private byte[] shortsToLittleEndianBytes(short[] samples, int sampleCount) {
        byte[] bytes = new byte[sampleCount * 2];
        for (int i = 0; i < sampleCount; i++) {
            bytes[2 * i] = (byte) (samples[i] & 0xff);
            bytes[2 * i + 1] = (byte) ((samples[i] >> 8) & 0xff);
        }
        return bytes;
    }

    private void writeWavHeader(OutputStream outputStream, long dataBytes) throws IOException {
        long totalDataLen = dataBytes + 36;
        long byteRate = SAMPLE_RATE * 2L;

        outputStream.write("RIFF".getBytes(StandardCharsets.US_ASCII));
        writeInt(outputStream, totalDataLen);
        outputStream.write("WAVE".getBytes(StandardCharsets.US_ASCII));
        outputStream.write("fmt ".getBytes(StandardCharsets.US_ASCII));
        writeInt(outputStream, 16);
        writeShort(outputStream, (short) 1);
        writeShort(outputStream, (short) 1);
        writeInt(outputStream, SAMPLE_RATE);
        writeInt(outputStream, byteRate);
        writeShort(outputStream, (short) 2);
        writeShort(outputStream, (short) 16);
        outputStream.write("data".getBytes(StandardCharsets.US_ASCII));
        writeInt(outputStream, dataBytes);
    }

    private void rewriteWavHeader(File wavFile, long dataBytes) throws IOException {
        byte[] audioBytes;
        try (FileInputStream inputStream = new FileInputStream(wavFile)) {
            ByteArrayOutputStream buffer = new ByteArrayOutputStream();
            byte[] chunk = new byte[8192];
            int bytesRead;
            while ((bytesRead = inputStream.read(chunk)) != -1) {
                buffer.write(chunk, 0, bytesRead);
            }
            audioBytes = buffer.toByteArray();
        }
        try (FileOutputStream outputStream = new FileOutputStream(wavFile)) {
            writeWavHeader(outputStream, dataBytes);
            outputStream.write(audioBytes, 44, audioBytes.length - 44);
        }
    }

    private void writeInt(OutputStream outputStream, long value) throws IOException {
        outputStream.write((int) (value & 0xff));
        outputStream.write((int) ((value >> 8) & 0xff));
        outputStream.write((int) ((value >> 16) & 0xff));
        outputStream.write((int) ((value >> 24) & 0xff));
    }

    private void writeShort(OutputStream outputStream, short value) throws IOException {
        outputStream.write(value & 0xff);
        outputStream.write((value >> 8) & 0xff);
    }

    private void sendRecordingToServer(File wavFile) throws Exception {
        String boundary = "MiniASRBoundary" + System.currentTimeMillis();
        byte[] requestBody = buildMultipartBody(boundary, wavFile);
        HttpURLConnection connection = (HttpURLConnection) new URL(SERVER_URL).openConnection();
        try {
            connection.setRequestMethod("POST");
            connection.setConnectTimeout(10000);
            connection.setReadTimeout(30000);
            connection.setDoOutput(true);
            connection.setFixedLengthStreamingMode(requestBody.length);
            connection.setRequestProperty("Connection", "close");
            connection.setRequestProperty("Accept", "application/json");
            connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);

            try (OutputStream outputStream = connection.getOutputStream()) {
                outputStream.write(requestBody);
                outputStream.flush();
            }

            int statusCode = connection.getResponseCode();
            InputStream rawStream = statusCode >= 200 && statusCode < 300
                    ? connection.getInputStream()
                    : connection.getErrorStream();
            String responseText = rawStream == null ? "" : readAllText(new BufferedInputStream(rawStream));
            if (statusCode < 200 || statusCode >= 300) {
                throw new IOException("Server returned " + statusCode + ": " + responseText);
            }
            displayPrediction(responseText);
        } finally {
            connection.disconnect();
        }
    }

    private byte[] buildMultipartBody(String boundary, File wavFile) throws IOException {
        ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
        String prefix = "--" + boundary + "\r\n"
                + "Content-Disposition: form-data; name=\"file\"; filename=\"recording.wav\"\r\n"
                + "Content-Type: audio/wav\r\n\r\n";
        outputStream.write(prefix.getBytes(StandardCharsets.UTF_8));

        try (FileInputStream inputStream = new FileInputStream(wavFile)) {
            byte[] buffer = new byte[8192];
            int bytesRead;
            while ((bytesRead = inputStream.read(buffer)) != -1) {
                outputStream.write(buffer, 0, bytesRead);
            }
        }

        String suffix = "\r\n--" + boundary + "--\r\n";
        outputStream.write(suffix.getBytes(StandardCharsets.UTF_8));
        return outputStream.toByteArray();
    }

    private String readAllText(BufferedInputStream inputStream) throws IOException {
        ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        int bytesRead;
        while ((bytesRead = inputStream.read(buffer)) != -1) {
            outputStream.write(buffer, 0, bytesRead);
        }
        return outputStream.toString(StandardCharsets.UTF_8.name());
    }

    private void displayPrediction(String responseText) throws Exception {
        JSONObject json = new JSONObject(responseText);
        String predictedLabel = json.getString("predicted_label");
        double confidence = json.getDouble("confidence");
        JSONArray topK = json.getJSONArray("top_k");

        StringBuilder builder = new StringBuilder();
        builder.append("Predicted: ").append(predictedLabel).append("\n");
        builder.append(String.format(Locale.US, "Confidence: %.4f\n\n", confidence));
        builder.append("Top-5 predictions:\n");
        for (int i = 0; i < topK.length(); i++) {
            JSONObject item = topK.getJSONObject(i);
            builder.append(i + 1)
                    .append(". ")
                    .append(item.getString("label"))
                    .append("  ")
                    .append(String.format(Locale.US, "%.4f", item.getDouble("probability")))
                    .append("\n");
        }

        runOnUiThread(() -> showMessage(builder.toString()));
    }

    private void showMessage(String message) {
        resultText.setText(message);
    }
}
