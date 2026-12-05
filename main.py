"""
Name:MALAIKA & MANAHIL| Roll No: [2258422,2258419] | Course: BSCS-AI (SPRING-2026)
Main Entry Point: AI Canteen - Smart Food Recommendation & Delivery System
Description: Menu-driven console interface calling all 4 separate modules.
"""

from module1_agent_search import run_module1
from module2_data_ml import run_module2, prepare_data, train_knn
from module3_nn_eval import run_module3, train_and_evaluate, predict_user_order
from module4_integrated import run_module4


def main():
    data, knn_clf, best_ann = None, None, None

    while True:
        print("\n=== AI CANTEEN: SMART FOOD RECOMMENDATION & DELIVERY ===")
        print("1. Module 1: Agent & Graph Search (BFS/DFS/A*)")
        print("2. Module 2: Data Pipeline, EDA, KNN & K-Means")
        print("3. Module 3: Keras ANN Training, Evaluation & Saving")
        print("4. Module 3 (Service): Predict Food & Risk for New Order")
        print("5. Module 4: Risk-Aware Routing, Re-Planning & Experiments")
        print("6. Run All Modules End-to-End")
        print("0. Exit")

        choice = input("Select option (0-6): ").strip()

        if choice == "1":
            run_module1()
        elif choice == "2":
            data, knn_clf, _ = run_module2()
        elif choice == "3":
            if data is None:
                data = prepare_data(show_plots=False)
                knn_clf, _ = train_knn(data, show_plots=False)
            best_ann = run_module3(data, knn_clf)
        elif choice == "4":
            predict_user_order()
        elif choice == "5":
            if best_ann is None:
                data = prepare_data(show_plots=False)
                knn_clf, _ = train_knn(data, show_plots=False)
                best_ann = train_and_evaluate(data, knn_clf, show_plots=False)
            run_module4(data, best_ann)
        elif choice == "6":
            run_module1()
            data, knn_clf, _ = run_module2()
            best_ann = run_module3(data, knn_clf)
            run_module4(data, best_ann)
        elif choice == "0":
            print("Exiting system. Goodbye!")
            break
        else:
            print("Invalid option! Please enter 0 to 6.")


if __name__ == "__main__":
    main()