#include <iostream>
#include <string>
#include <string_view>

// third-party libraries
#include <gst/analytics/analytics.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <opencv2/opencv.hpp>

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
    gst_buffer_unmap(buffer_of_sample, &map);
    gst_sample_unref(yolov_sample);
    return true;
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
    while (true) {
        bool is_process_sampled = process_sample(appsink_elem_for_yolov, frame);
        if (is_process_sampled) {
            cv::imshow("yolo_out", frame);
            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 27)
                break;
        } else {
            std::cerr << "Couldn't process samples. Breaking from loop" << std::endl;
            break;
        }
    }

    gst_object_unref(appsink_yolov);
    gst_element_set_state(gst_pipeline, GST_STATE_NULL);
    gst_object_unref(gst_pipeline);
}