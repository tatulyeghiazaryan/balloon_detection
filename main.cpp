#include <condition_variable>
#include <future>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>

// third-party libraries
#include <gst/analytics/analytics.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <opencv2/opencv.hpp>

std::mutex mtx_for_frame;
std::condition_variable frame_cv;
bool frame_ready = false;

/**
 * @brief Parses a GStreamer pipeline description string and creates the pipeline.
 *
 * Logs any parse error, releases partial resources, and returns nullptr if parsing
 * fails or produces a null pipeline.
 *
 * @param pipeline_str GStreamer launch-syntax pipeline description.
 * @return Pointer to the newly created GstElement pipeline, or nullptr if pipeline
 *         creation was unsuccessful.
 */
GstElement* create_pipeline(const std::string_view pipeline_str) {
    GError* error = nullptr;
    GstElement* gst_pipeline = gst_parse_launch(pipeline_str.data(), &error);
    if (error || !gst_pipeline) {
        std::cerr << "There was an error parsing the pipeline" << std::endl;
        if (error) {
            std::cout << "Error message is: " << error->message << std::endl;
            g_clear_error(&error);
        }
        if (gst_pipeline) {
            gst_object_unref(gst_pipeline);
        }
        return nullptr;
    }
    return gst_pipeline;
}

/**
 * @brief Transitions a GStreamer pipeline to PLAYING and verifies its state.
 *
 * Waits up to 5 seconds for the state change to complete.
 *
 * @param gst_pipeline Pointer to the GStreamer pipeline element to start.
 * @return true if the pipeline reached GST_STATE_PLAYING without failure or async status;
 *         false otherwise.
 */
bool start_and_check_pipeline(GstElement* gst_pipeline) {
    GstState current_state = GST_STATE_NULL;
    GstState pending_state = GST_STATE_VOID_PENDING;
    GstStateChangeReturn ret = gst_element_set_state(gst_pipeline, GST_STATE_PLAYING);
    if (ret == GST_STATE_CHANGE_FAILURE) {
        return false;
    }
    ret = gst_element_get_state(gst_pipeline, &current_state, &pending_state, 5 * GST_SECOND);
    return ret != GST_STATE_CHANGE_FAILURE && ret != GST_STATE_CHANGE_ASYNC &&
           current_state == GST_STATE_PLAYING;
}

/**
 * @brief Iterates over analytics metadata and draws object-detection overlays onto @p frame.
 *
 * Extracts bounding boxes, object labels, and confidence scores from @p meta and
 * renders rectangles and text annotations in-place on @p frame.
 *
 * @param meta       Pointer to the GstAnalyticsRelationMeta attached to the video buffer.
 * @param[in,out] frame OpenCV BGR image matrix to annotate in-place.
 */
void draw_detections(GstAnalyticsRelationMeta* meta, cv::Mat& frame) {
    gpointer state = nullptr;
    GstAnalyticsMtd mtd;
    while (gst_analytics_relation_meta_iterate(meta, &state, GST_ANALYTICS_MTD_TYPE_ANY, &mtd)) {
        gint x, y, w, h;
        gfloat conf = 0.0f;
        if (gst_analytics_od_mtd_get_location(&mtd, &x, &y, &w, &h, &conf)) {
            GQuark q = gst_analytics_od_mtd_get_obj_type(&mtd);
            const gchar* lbl = g_quark_to_string(q);
            lbl = lbl ? lbl : "unknown";
            cv::rectangle(frame, cv::Rect(x, y, w, h), cv::Scalar(0, 255, 0), 3);
            cv::putText(frame, std::string(lbl) + " " + cv::format("%.2f", conf),
                        cv::Point(x, std::max(30, y - 10)), cv::FONT_HERSHEY_SIMPLEX, 0.9,
                        cv::Scalar(0, 255, 0), 2);
        }
    }
}

/**
 * @brief Pulls one sample from the YOLO appsink, maps its frame, and draws detections.
 *
 * Pulls a GstSample from @p appsink_elem_for_yolov, maps the video buffer into @p frame
 * (640x640 CV_8UC3), retrieves GstAnalyticsRelationMeta, and invokes draw_detections().
 *
 * @param appsink_elem_for_yolov Pointer to the GstAppSink producing inference samples.
 * @param[out] frame             Output OpenCV matrix populated from the mapped buffer.
 * @return true if a sample was pulled, mapped, and annotated; false on any failure.
 */
bool process_sample(GstAppSink* appsink_elem_for_yolov, cv::Mat& frame) {
    GstSample* yolov_sample = gst_app_sink_pull_sample(appsink_elem_for_yolov);
    if (!yolov_sample) {
        std::cerr << "Couldn't pull yolov sample" << std::endl;
        return false;
    }

    GstBuffer* buffer_of_sample = gst_sample_get_buffer(yolov_sample);
    if (!buffer_of_sample) {
        std::cerr << "There was a problem getting buffer from sample" << std::endl;
        gst_sample_unref(yolov_sample);
        return false;
    }

    GstMapInfo map;
    if (!gst_buffer_map(buffer_of_sample, &map, GST_MAP_READ)) {
        std::cerr << "Could not map buffer" << std::endl;
        gst_sample_unref(yolov_sample);
        return false;
    } else {
        frame = cv::Mat(640, 640, CV_8UC3, map.data).clone();
    }

    // get bounding boxes information
    GstAnalyticsRelationMeta* meta = gst_buffer_get_analytics_relation_meta(buffer_of_sample);
    if (!meta) {
        std::cerr << "Could not get GstAnalyticsRelationMeta.\n";
        gst_sample_unref(yolov_sample);
        gst_buffer_unmap(buffer_of_sample, &map);
        return false;
    }
    draw_detections(meta, frame);
    {
        std::lock_guard lock(mtx_for_frame);
        frame_ready = true;
        frame_cv.notify_one();
    }
    gst_buffer_unmap(buffer_of_sample, &map);
    gst_sample_unref(yolov_sample);
    return true;
}

/**
 * @brief Waits for a frame to be ready and writes it to the video.
 *
 * Blocks on the frame condition variable until @c frame_ready is true, then
 * appends @p frame to the already-open video writer.
 *
 * @param writer Open video writer that receives the frame.
 * @param frame Annotated frame to append.
 */
void write_to_file(cv::VideoWriter& writer, cv::Mat& frame) {
    std::unique_lock lock(mtx_for_frame);
    frame_cv.wait(lock, [&] { return frame_ready; });
    writer.write(frame);
}

/**
 * @brief Opens the video writer when recording is enabled.
 *
 * Configures the writer for 640x640 color frames at 30 FPS. If recording is
 * disabled, this function leaves @p writer unchanged. Reports an error if the
 * output file cannot be opened.
 *
 * @param writer Video writer to initialize.
 * @param is_write_to_file Whether video recording is enabled.
 */
void check_and_init_record_config(cv::VideoWriter& writer, bool is_write_to_file)
{
    if (is_write_to_file) {
        const std::string output_path = "output.mp4";
        const double fps = 30.0;
        const cv::Size frame_size(640, 640);
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        if (!writer.open("output.mp4", fourcc, fps, frame_size, true)) {
            std::cerr << "Failed to open videowriter for: " << output_path << std::endl;
        }
    }
}

/**
 * @brief Entry point: initializes GStreamer, runs the detection loop, and displays output.
 *
 * Builds the camera, preprocessing, onnxinference, yolov8tensordec, and appsink pipeline,
 * displays annotated frames in an OpenCV window until 'q' or Esc is pressed, and
 * tears down GStreamer resources on exit.
 *
 * @param argc Number of command-line arguments.
 * @param argv Array of command-line argument strings.
 * @return 0 on normal completion, or 1 if the appsink element cannot be retrieved or cast.
 */
int main(int argc, char* argv[]) {
    std::string model_path = "./balloon_detection_model.onnx";
    std::string label_path = "./labels.txt";
    const std::string pipeline_str =
        "autovideosrc ! "
        "video/x-raw, width=1920,height=1080,framerate=30/1 ! "
        "queue leaky=downstream max-size-buffers=1 ! "
        "videoconvert ! videoscale add-borders=true ! "
        "video/x-raw,format=BGR,width=640,height=640 ! "
        "onnxinference model-file=" +
        model_path +
        " ! "
        "yolov8tensordec label-file=" +
        label_path +
        " "
        "box-confidence-threshold=0.25 class-confidence-threshold=0.7 iou-threshold=0.45 ! "
        "appsink name=yolo_sink emit-signals=false max-buffers=1 drop=true sync=false";

    gst_init(&argc, &argv);
    GstElement* gst_pipeline = create_pipeline(pipeline_str);
    if (!gst_pipeline) {
        std::cerr << "Pipeline was not created properly" << std::endl;
        return 1;
    }
    std::string is_write_to_file_str = "no";
    std::cout << "Do you want to record a video of the process? Answer yes or no" << std::endl;
    std::cin >> is_write_to_file_str;
    std::transform(is_write_to_file_str.begin(), is_write_to_file_str.end(),
                   is_write_to_file_str.begin(), [](unsigned char c) { return std::tolower(c); });
    bool is_write_to_file = (is_write_to_file_str == "yes" || is_write_to_file_str == "y");
    bool status_of_pipeline = start_and_check_pipeline(gst_pipeline);
    if (!status_of_pipeline) {
        std::cerr << "Pipeline did not reach playing state" << std::endl;
        gst_element_set_state(gst_pipeline, GST_STATE_NULL);
        gst_object_unref(gst_pipeline);
        return 1;
    }

    GstElement* appsink_yolov = gst_bin_get_by_name(GST_BIN(gst_pipeline), "yolo_sink");
    if (!appsink_yolov) {
        std::cerr << "Couldn't create appsink yolov" << std::endl;
        gst_element_set_state(gst_pipeline, GST_STATE_NULL);
        gst_object_unref(gst_pipeline);
        return 1;
    }
    cv::Mat frame;
    GstAppSink* appsink_elem_for_yolov = GST_APP_SINK(appsink_yolov);
    if (!appsink_elem_for_yolov) {
        std::cerr << "There was a problem instantiation appsink_elem_for_yolov" << std::endl;
        gst_object_unref(appsink_yolov);
        gst_element_set_state(gst_pipeline, GST_STATE_NULL);
        gst_object_unref(gst_pipeline);
        return 1;
    }
    cv::VideoWriter writer;
    check_and_init_record_config(writer, is_write_to_file);
    while (true) {
        std::future<bool> result =
            std::async(std::launch::async, process_sample, appsink_elem_for_yolov, std::ref(frame));
        bool is_process_sampled = result.get();
        if (is_process_sampled) {
            cv::imshow("yolo_out", frame);
            if (is_write_to_file && writer.isOpened()) {
                write_to_file(writer, frame);
            }
            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 27)
                break;
        } else {
            std::cerr << "Couldn't process samples. Breaking from loop" << std::endl;
            break;
        }
    }
    writer.release();
    gst_object_unref(appsink_yolov);
    gst_element_set_state(gst_pipeline, GST_STATE_NULL);
    gst_object_unref(gst_pipeline);
}