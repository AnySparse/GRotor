#include "Lshape_route.hpp"
#include "Lshape_route_detour.hpp"
#include "graph.hpp"
#include "database.hpp"
#include "database_cuda.hpp"

void cuda_warmup() {
    int dummy = 0;
    int* d_dummy;
    cudaMalloc(&d_dummy, sizeof(int));
    cudaMemcpy(d_dummy, &dummy, sizeof(int), cudaMemcpyHostToDevice);
    cudaFree(d_dummy);
    cudaDeviceSynchronize();
}
void async_cuda_init() {
    std::thread init_thread([]() {
        cuda_warmup();
    });
    init_thread.detach();
}

static void check_phase2_setup(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "InstantGR2 phase-two setup (%s): %s\n", operation, cudaGetErrorString(status));
        // The phase-one output worker may still be reading global routing data.
        // A fatal CUDA error must not run global destructors beneath that worker.
        std::_Exit(EXIT_FAILURE);
    }
}

void route() {
    build_cuda_database();
    const bool bounded_host_memory = INSTANTGR2_HOST_MEMORY_SAVING && nets.size() > 16000000;
    printf("HOST_MEMORY_POLICY saving=%d bounded_preparation=%d\n",
           INSTANTGR2_HOST_MEMORY_SAVING, int(bounded_host_memory));

    auto check_shared_memory = [](cudaError_t status, const char* kernel, size_t bytes) {
        if (status != cudaSuccess) {
            fprintf(stderr, "%s requires %zu bytes of dynamic shared memory: %s\n",
                    kernel, bytes, cudaGetErrorString(status));
            exit(EXIT_FAILURE);
        }
    };
    const size_t prefix_bytes = sizeof(double) * XY;
    const size_t demand_bytes = sizeof(int) * XY;
    check_shared_memory(cudaFuncSetAttribute(graph::compute_presum,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, prefix_bytes), "compute_presum", prefix_bytes);
    check_shared_memory(cudaFuncSetAttribute(graph::compute_presum_general,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, demand_bytes), "compute_presum_general", demand_bytes);
    for(int i = 0; i < db::nets.size(); i++)
        if(db::nets[i].pins.size() == 1) nets2output.push(i);
    thread output_thread1(graph::output_nets);
    
    vector<int> nets2route_all;
    nets2route_all.resize(nets.size());
    for(int i = 0; i < nets.size(); i++) nets2route_all[i] = i;
    Lshape_route::Lshape_route(nets2route_all);
    if (INSTANTGR2_HOST_MEMORY_SAVING) vector<int>().swap(nets2route_all);
    if(LOG) graph::report_score();
    output_thread1.join();

    int of_threshold = 0;

    if(nets.size() > 5000000) mode = 1;
    if(nets.size() > 20000000) mode = 2;

    graph::extract_congestionView<<<BLOCK_NUM(X * Y), THREAD_NUM>>> ();
    graph::extract_congestionView_xsum<<<Y, THREAD_NUM, sizeof(float) * X>>> ();
    graph::extract_congestionView_ysum<<<X, THREAD_NUM, sizeof(float) * Y>>> ();
    auto of_nets = graph::ripup(of_threshold);
    graph::finish_nets(of_nets.second);
    thread output_thread2(graph::output_nets);
    int accu_pin = 0;
    for(int i=0; i < of_nets.first.size(); i++)
    {
        int net_id = of_nets.first[i];
        pin_cnt_sum_phase2_cpu[net_id] = accu_pin;
        accu_pin+=nets[net_id].pins.size();
        ripup_flag_cpu[net_id] = 1;
    }
    PIN_NUM_PHASE2 = accu_pin;
    check_phase2_setup(cudaMallocManaged(&routes_phase2, (ROUTE_PER_PIN_PHASE2 * PIN_NUM_PHASE2 + 1) * sizeof(int)),
                       "allocate routes");
    // build_cuda_database already allocated ripup_flag for every net.
    check_phase2_setup(cudaMemcpy(ripup_flag, ripup_flag_cpu.data(), (1 + NET_NUM) * sizeof(int), cudaMemcpyHostToDevice),
                       "upload ripup flags");
    check_phase2_setup(cudaMemcpy(pin_acc_num_phase2, pin_cnt_sum_phase2_cpu.data(), (1 + NET_NUM) * sizeof(int), cudaMemcpyHostToDevice),
                       "upload pin offsets");
    check_phase2_setup(cudaGetLastError(), "kernel launch");
    check_phase2_setup(cudaDeviceSynchronize(), "synchronize");
    if (bounded_host_memory) {
        const double barrier_start = elapsed_time();
        // Output reads the saved routes, while the detour builder only needs
        // overflow subnets. Finish output before releasing completed objects.
        output_thread2.join();
        for (int id : of_nets.second) nets[id] = cudb::net{};
        vector<int>().swap(of_nets.second);
        trim_host_memory();
        printf("HOST_PREPARATION_BARRIER elapsed_ms=%.3f completed_topology_released=1\n",
               (elapsed_time() - barrier_start) * 1000.);
        fflush(stdout);
    }
    Lshape_route_detour::Lshape_route_detour_wrap(of_nets.first);
    if(LOG) graph::report_score();
    if (output_thread2.joinable()) output_thread2.join();
    graph::finish_nets(of_nets.first);
    graph::output_nets();
}

void runtime_breakdown() {
    const int width = 20;
    double total_time = elapsed_time();
    cout << fixed << setprecision(2);
    cout << endl << setw(width * 3) << setfill('-') << "-" << setfill(' ') << endl;
    cout << setw(width) << "Procedure" << setw(width) << "time (s)" << setw(width) << "percent (%)" << endl;
    cout << setw(width * 3) << setfill('.') << "." << setfill(' ') << endl;
    cout << setw(width) << "input" << setw(width) << input_time << setw(width) << input_time / total_time * 100 << endl;
    cout << setw(width) << "Lshape Route" << setw(width) << Lshape_time << setw(width) << Lshape_time / total_time * 100 << endl;
    cout << setw(width) << "DAG Route" << setw(width) << DAG_time << setw(width) << DAG_time / total_time * 100 << endl;
    cout << setw(width) << "total" << setw(width) << total_time << setw(width) << total_time / total_time * 100 << endl;
    cout << setw(width * 3) << setfill('-') << "-" << setfill(' ') << endl << endl;
}



int main(int argc, char *argv[]) {
    if (argc < 7 || (argc - 7) % 2 != 0) {
        fprintf(stderr, "Usage: %s -cap <file> -net <file> -out <file> [--sparsity <positive integer>] [--batching cpu|gpu|dual]\n", argv[0]);
        return EXIT_FAILURE;
    }
    for (int i = 7; i < argc; i += 2) {
        try {
            const std::string option = argv[i], value = argv[i + 1];
            if (option == "--batching") {
                if (value != "cpu" && value != "gpu" && value != "dual") throw std::invalid_argument("invalid backend");
                cudb::batch_on_cpu = value != "gpu";
                cudb::batch_measure_both = value == "dual";
            } else if (option == "--sparsity") {
                size_t parsed = 0;
                const int sparsity = std::stoi(value, &parsed);
                if (parsed != value.size() || sparsity < 1) throw std::invalid_argument("invalid sparsity");
                cudb::batch_sparsity_override = sparsity;
            } else {
                throw std::invalid_argument("unknown option");
            }
        } catch (const std::exception&) {
            fprintf(stderr, "Invalid option: %s %s; expected --sparsity <positive integer> or --batching cpu|gpu|dual\n", argv[i], argv[i + 1]);
            return EXIT_FAILURE;
        }
    }
    printf("CONGESTION_REDUCTION=per-cell\n");
    program_start = std::chrono::high_resolution_clock::now();
    async_cuda_init();
    const int cap_file_idx = 2, net_file_idx = 4, out_file_idx = 6;
    db::read(argv[cap_file_idx], argv[net_file_idx]);
    out_file = fopen(argv[out_file_idx], "w");
    readLUT();
    route();
    fclose(out_file);
    if(LOG) runtime_breakdown();
    quick_exit(0);
}
